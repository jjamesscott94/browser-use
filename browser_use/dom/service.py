import logging
from importlib import resources
from typing import Iterator, Optional

from playwright.async_api import Page

from browser_use.dom.history_tree_processor.view import Coordinates
from browser_use.dom.views import (
	MAX_ATTRIBUTE_CHARS,
	MAX_DOM_DEPTH,
	MAX_DOM_NODES,
	MAX_DOM_TOTAL_CHARS,
	MAX_TEXT_CHARS,
	CoordinateSet,
	DOMBaseNode,
	DOMElementNode,
	DOMState,
	DOMTextNode,
	SelectorMap,
	ViewportInfo,
)

logger = logging.getLogger(__name__)

_EXHAUSTED = object()


class DomService:
	def __init__(self, page: Page):
		self.page = page
		self.xpath_cache = {}

	# region - Clickable elements
	async def get_clickable_elements(
		self,
		highlight_elements: bool = True,
		focus_element: int = -1,
		viewport_expansion: int = 0,
	) -> DOMState:
		element_tree = await self._build_dom_tree(highlight_elements, focus_element, viewport_expansion)
		selector_map = self._create_selector_map(element_tree)

		return DOMState(element_tree=element_tree, selector_map=selector_map)

	async def _build_dom_tree(
		self,
		highlight_elements: bool,
		focus_element: int,
		viewport_expansion: int,
	) -> DOMElementNode:
		js_code = resources.read_text('browser_use.dom', 'buildDomTree.js')

		args = {
			'doHighlightElements': highlight_elements,
			'focusHighlightIndex': focus_element,
			'viewportExpansion': viewport_expansion,
			'maxDepth': MAX_DOM_DEPTH,
			'maxNodes': MAX_DOM_NODES,
			'maxAttributeChars': MAX_ATTRIBUTE_CHARS,
			'maxTextChars': MAX_TEXT_CHARS,
			'maxTotalChars': MAX_DOM_TOTAL_CHARS,
		}

		eval_page = await self.page.evaluate(js_code, args)  # This is quite big, so be careful
		html_to_dict = self._parse_node(eval_page)

		if html_to_dict is None or not isinstance(html_to_dict, DOMElementNode):
			raise ValueError('Failed to parse HTML to dictionary')

		return html_to_dict

	def _create_selector_map(self, element_tree: DOMElementNode) -> SelectorMap:
		selector_map = {}

		def process_node(node: DOMBaseNode, depth: int):
			if isinstance(node, DOMElementNode):
				if node.highlight_index is not None:
					selector_map[node.highlight_index] = node

				if depth < MAX_DOM_DEPTH:
					for child in node.children:
						process_node(child, depth + 1)

		process_node(element_tree, 1)
		return selector_map

	def _parse_node(
		self,
		node_data: dict,
		parent: Optional[DOMElementNode] = None,
	) -> Optional[DOMBaseNode]:
		"""Parse the tree returned by buildDomTree.js iteratively, keeping at most MAX_DOM_DEPTH
		levels and MAX_DOM_NODES nodes (a pre-order prefix of the tree)."""
		root = self._parse_single_node(node_data, parent)
		if root is None:
			return None

		node_count = 1
		stack: list[tuple[DOMElementNode, Iterator, int]] = []
		if isinstance(root, DOMElementNode):
			stack.append((root, iter(node_data.get('children') or []), 1))

		while stack and node_count < MAX_DOM_NODES:
			element, pending, depth = stack[-1]
			child_data = next(pending, _EXHAUSTED) if depth < MAX_DOM_DEPTH else _EXHAUSTED
			if child_data is _EXHAUSTED:
				stack.pop()
				continue
			child = self._parse_single_node(child_data, element)
			if child is None:
				continue
			element.children.append(child)
			node_count += 1
			if isinstance(child, DOMElementNode):
				stack.append((child, iter(child_data.get('children') or []), depth + 1))

		return root

	def _parse_single_node(
		self,
		node_data: dict,
		parent: Optional[DOMElementNode],
	) -> Optional[DOMBaseNode]:
		if not node_data or not isinstance(node_data, dict):
			return None

		if node_data.get('type') == 'TEXT_NODE':
			text = node_data.get('text') or ''
			text_node = DOMTextNode(
				text=text[:MAX_TEXT_CHARS] if isinstance(text, str) else '',
				is_visible=node_data.get('isVisible', False),
				parent=parent,
			)
			return text_node

		tag_name = node_data['tagName']

		# Parse coordinates if they exist
		viewport_coordinates = None
		page_coordinates = None
		viewport_info = None

		if 'viewportCoordinates' in node_data:
			viewport_coordinates = CoordinateSet(
				top_left=Coordinates(**node_data['viewportCoordinates']['topLeft']),
				top_right=Coordinates(**node_data['viewportCoordinates']['topRight']),
				bottom_left=Coordinates(**node_data['viewportCoordinates']['bottomLeft']),
				bottom_right=Coordinates(**node_data['viewportCoordinates']['bottomRight']),
				center=Coordinates(**node_data['viewportCoordinates']['center']),
				width=node_data['viewportCoordinates']['width'],
				height=node_data['viewportCoordinates']['height'],
			)

		if 'pageCoordinates' in node_data:
			page_coordinates = CoordinateSet(
				top_left=Coordinates(**node_data['pageCoordinates']['topLeft']),
				top_right=Coordinates(**node_data['pageCoordinates']['topRight']),
				bottom_left=Coordinates(**node_data['pageCoordinates']['bottomLeft']),
				bottom_right=Coordinates(**node_data['pageCoordinates']['bottomRight']),
				center=Coordinates(**node_data['pageCoordinates']['center']),
				width=node_data['pageCoordinates']['width'],
				height=node_data['pageCoordinates']['height'],
			)

		if 'viewport' in node_data:
			viewport_info = ViewportInfo(
				scroll_x=node_data['viewport']['scrollX'],
				scroll_y=node_data['viewport']['scrollY'],
				width=node_data['viewport']['width'],
				height=node_data['viewport']['height'],
			)

		attributes = {
			key: value[:MAX_ATTRIBUTE_CHARS] if isinstance(value, str) else value
			for key, value in (node_data.get('attributes') or {}).items()
		}

		element_node = DOMElementNode(
			tag_name=tag_name,
			xpath=node_data['xpath'],
			attributes=attributes,
			children=[],  # Filled by _parse_node
			is_visible=node_data.get('isVisible', False),
			is_interactive=node_data.get('isInteractive', False),
			is_top_element=node_data.get('isTopElement', False),
			highlight_index=node_data.get('highlightIndex'),
			shadow_root=node_data.get('shadowRoot', False),
			parent=parent,
			viewport_coordinates=viewport_coordinates,
			page_coordinates=page_coordinates,
			viewport_info=viewport_info,
		)

		return element_node

	# endregion
