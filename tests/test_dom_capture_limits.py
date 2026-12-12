"""Bounds for DOM capture.

An attacker-controlled page is captured on every agent step. These tests require
that capture, parsing, and the later tree walks keep a bounded tree: at most
MAX_DOM_DEPTH nodes on a root-to-leaf path, at most MAX_DOM_NODES nodes in
total, and no attribute value longer than MAX_ATTRIBUTE_CHARS. A walk must keep
the prefix of the tree (the node at the cap) and must not raise, recurse to the
interpreter limit, or retain nodes past the cap.

They fail while those walks are unbounded.
"""

import os

os.environ.setdefault('ANONYMIZED_TELEMETRY', 'false')

from contextlib import asynccontextmanager
from unittest.mock import MagicMock

import pytest

from browser_use.agent.service import Agent
from browser_use.agent.views import AgentBrain
from browser_use.browser.browser import Browser, BrowserConfig
from browser_use.browser.context import BrowserContext, BrowserContextConfig
from browser_use.dom.history_tree_processor.service import HistoryTreeProcessor
from browser_use.dom.service import DomService
from browser_use.dom.views import DOMElementNode, DOMTextNode, ElementTreeSerializer

# Root-inclusive path length. Depth 64 is kept; depth 65 must not be.
MAX_DOM_DEPTH = 64
MAX_DOM_NODES = 2000
MAX_ATTRIBUTE_CHARS = 8192


def node_count(node) -> int:
	count = 0
	stack = [node]
	while stack:
		current = stack.pop()
		count += 1
		children = getattr(current, 'children', None) or []
		for child in children:
			if child is not None:
				stack.append(child)
	return count


def node_depth(node) -> int:
	best = 0
	stack = [(node, 1)]
	while stack:
		current, depth = stack.pop()
		if depth > best:
			best = depth
		children = getattr(current, 'children', None) or []
		for child in children:
			if child is not None:
				stack.append((child, depth + 1))
	return best


def collected_ids(node) -> set[str]:
	found: set[str] = set()
	stack = [node]
	while stack:
		current = stack.pop()
		attributes = getattr(current, 'attributes', None) or {}
		element_id = attributes.get('id')
		if element_id:
			found.add(element_id)
		children = getattr(current, 'children', None) or []
		for child in children:
			if child is not None:
				stack.append(child)
	return found


def attribute_lengths(node) -> list[int]:
	lengths: list[int] = []
	stack = [node]
	while stack:
		current = stack.pop()
		attributes = getattr(current, 'attributes', None) or {}
		for value in attributes.values():
			if isinstance(value, str):
				lengths.append(len(value))
		children = getattr(current, 'children', None) or []
		for child in children:
			if child is not None:
				stack.append(child)
	return lengths


def nested_elements(depth: int) -> str:
	"""Body plus `depth` nested divs. Body is capture depth 1, so div i is depth i+1."""
	opens: list[str] = []
	for index in range(1, depth + 1):
		element_depth = index + 1
		if element_depth == MAX_DOM_DEPTH:
			opens.append('<div id="at-cap">')
		elif element_depth == MAX_DOM_DEPTH + 1:
			opens.append('<div id="past-cap">')
		else:
			opens.append('<div>')
	return '<html><body>' + ''.join(opens) + ('</div>' * depth) + '</body></html>'


def wide_elements(count: int) -> str:
	spans = []
	for index in range(count):
		if index == 0:
			spans.append('<span id="wide-kept">k</span>')
		elif index == count - 1:
			spans.append('<span id="wide-dropped">d</span>')
		else:
			spans.append('<span>x</span>')
	return '<html><body>' + ''.join(spans) + '</body></html>'


def build_element_chain(length: int) -> tuple[DOMElementNode, list[DOMElementNode]]:
	root = DOMElementNode(
		tag_name='div',
		xpath='/div',
		attributes={'id': 'root'},
		children=[],
		is_visible=True,
		parent=None,
	)
	nodes = [root]
	current = root
	for index in range(2, length + 1):
		child = DOMElementNode(
			tag_name='div',
			xpath=f'/div[{index}]',
			attributes={},
			children=[],
			is_visible=True,
			parent=current,
		)
		current.children.append(child)
		nodes.append(child)
		current = child
	return root, nodes


def parser_payload(depth: int) -> dict:
	"""Nested dict in the shape buildDomTree.js returns. Depth is root-inclusive."""
	node: dict = {
		'tagName': 'div',
		'xpath': '/div',
		'attributes': {'id': 'leaf'},
		'children': [],
		'isVisible': True,
		'isInteractive': False,
		'isTopElement': False,
	}
	for element_depth in range(depth - 1, 0, -1):
		attributes = {}
		if element_depth == MAX_DOM_DEPTH:
			attributes['id'] = 'at-cap'
		elif element_depth == MAX_DOM_DEPTH + 1:
			attributes['id'] = 'past-cap'
		node = {
			'tagName': 'div',
			'xpath': '/div',
			'attributes': attributes,
			'children': [node],
			'isVisible': True,
			'isInteractive': False,
			'isTopElement': False,
		}
	return node


@asynccontextmanager
async def capture_context():
	browser = Browser(config=BrowserConfig(headless=True))
	context = BrowserContext(
		browser=browser,
		config=BrowserContextConfig(
			highlight_elements=True,
			viewport_expansion=500,
			minimum_wait_page_load_time=0,
			wait_for_network_idle_page_load_time=0,
			maximum_wait_page_load_time=2,
		),
	)
	try:
		yield context
	finally:
		await context.close()
		await browser.close()


def assert_bounded(node) -> None:
	assert node_depth(node) <= MAX_DOM_DEPTH
	assert node_count(node) <= MAX_DOM_NODES
	assert all(length <= MAX_ATTRIBUTE_CHARS for length in attribute_lengths(node))


def assert_prefix_kept(node) -> None:
	found = collected_ids(node)
	assert 'at-cap' in found
	assert 'past-cap' not in found
	assert_bounded(node)


async def done_step(agent: Agent) -> None:
	async def get_next_action(_messages):
		action = agent.ActionModel(done={'text': 'ok'})
		return agent.AgentOutput(
			current_state=AgentBrain(
				page_summary='Captured a bounded tree',
				evaluation_previous_goal='Success',
				memory='DOM capture stayed within the cap',
				next_goal='Finish',
			),
			action=[action],
		)

	agent.get_next_action = get_next_action  # type: ignore[method-assign]
	await agent.step()


@pytest.mark.asyncio
async def test_small_page_and_shallow_iframe_are_captured():
	"""A normal document, including one same-origin frame, is still captured."""
	html = (
		'<html><body>'
		'<button id="go">Go</button>'
		'<iframe id="frame" srcdoc="&lt;html&gt;&lt;body&gt;&lt;button id=&quot;inner&quot;&gt;In&lt;/button&gt;&lt;/body&gt;&lt;/html&gt;"></iframe>'
		'</body></html>'
	)
	async with capture_context() as context:
		page = await context.get_current_page()
		await page.set_content(html, wait_until='domcontentloaded')
		state = await context.get_state()
		found = collected_ids(state.element_tree)
		assert 'go' in found
		assert 'inner' in found
		assert_bounded(state.element_tree)
		rendered = state.element_tree.clickable_elements_to_string(include_attributes=['id'])
		assert 'go' in rendered
		assert 'inner' in rendered


@pytest.mark.asyncio
async def test_deep_dom_capture_keeps_prefix_and_stops():
	"""A page nested far past the stack limit must not overflow the capture."""
	async with capture_context() as context:
		page = await context.get_current_page()
		await page.set_content(nested_elements(200), wait_until='domcontentloaded')
		state = await context.get_state()
		assert_prefix_kept(state.element_tree)


@pytest.mark.asyncio
async def test_wide_dom_capture_stops_at_node_cap():
	"""A wide page must not be retained in full."""
	async with capture_context() as context:
		page = await context.get_current_page()
		await page.set_content(wide_elements(3000), wait_until='domcontentloaded')
		state = await context.get_state()
		found = collected_ids(state.element_tree)
		assert node_count(state.element_tree) <= MAX_DOM_NODES
		assert 'wide-kept' in found
		assert 'wide-dropped' not in found
		assert_bounded(state.element_tree)
		rendered = state.element_tree.clickable_elements_to_string(include_attributes=['id'])
		assert 'wide-dropped' not in rendered


@pytest.mark.asyncio
async def test_nested_same_origin_iframes_stop_at_depth_cap():
	"""The frame walk uses the same recursion and the same depth cap."""
	async with capture_context() as context:
		page = await context.get_current_page()
		await page.set_content('<html><body></body></html>', wait_until='domcontentloaded')
		await page.evaluate(
			"""(cap) => {
				let parent = document.body;
				for (let depth = 2; depth <= cap + 20; depth++) {
					const iframe = document.createElement('iframe');
					if (depth === cap) iframe.id = 'at-cap';
					if (depth === cap + 1) iframe.id = 'past-cap';
					parent.appendChild(iframe);
					const doc = iframe.contentDocument;
					doc.open();
					doc.write('<!doctype html><html><body></body></html>');
					doc.close();
					parent = doc.body;
				}
			}""",
			MAX_DOM_DEPTH,
		)
		state = await context.get_state()
		assert_prefix_kept(state.element_tree)


@pytest.mark.asyncio
async def test_nested_shadow_roots_stop_at_depth_cap():
	"""Shadow roots are walked by the same recursive capture."""
	async with capture_context() as context:
		page = await context.get_current_page()
		await page.set_content('<html><body></body></html>', wait_until='domcontentloaded')
		await page.evaluate(
			"""(cap) => {
				let host = document.createElement('div');
				document.body.appendChild(host);
				for (let depth = 2; depth <= cap + 20; depth++) {
					if (depth === cap) host.id = 'at-cap';
					if (depth === cap + 1) host.id = 'past-cap';
					const root = host.attachShadow({mode: 'open'});
					const next = document.createElement('div');
					root.appendChild(next);
					host = next;
				}
			}""",
			MAX_DOM_DEPTH,
		)
		state = await context.get_state()
		assert_prefix_kept(state.element_tree)


@pytest.mark.asyncio
async def test_oversized_attribute_is_not_retained():
	"""Serialized attribute values are capped with the rest of the tree."""
	blob = 'A' * (MAX_ATTRIBUTE_CHARS + 50000)
	html = f'<html><body><div id="holder" data-blob="{blob}">t</div></body></html>'
	async with capture_context() as context:
		page = await context.get_current_page()
		await page.set_content(html, wait_until='domcontentloaded')
		state = await context.get_state()
		assert 'holder' in collected_ids(state.element_tree)
		assert_bounded(state.element_tree)


def test_parse_node_bounds_a_deep_tree():
	"""The Python parser must not recurse to the interpreter limit."""
	service = DomService(page=MagicMock())
	parsed = service._parse_node(parser_payload(2000))
	assert parsed is not None
	assert_prefix_kept(parsed)
	selector_map = service._create_selector_map(parsed)
	assert len(selector_map) <= MAX_DOM_NODES


def test_parse_node_bounds_a_wide_tree():
	service = DomService(page=MagicMock())
	children = []
	for index in range(4000):
		attributes = {}
		if index == 0:
			attributes['id'] = 'wide-kept'
		elif index == 3999:
			attributes['id'] = 'wide-dropped'
		children.append(
			{
				'tagName': 'span',
				'xpath': '/span',
				'attributes': attributes,
				'children': [],
				'isVisible': True,
				'isInteractive': False,
				'isTopElement': False,
			}
		)
	parsed = service._parse_node(
		{
			'tagName': 'body',
			'xpath': '/body',
			'attributes': {},
			'children': children,
			'isVisible': True,
			'isInteractive': False,
			'isTopElement': False,
		}
	)
	assert parsed is not None
	found = collected_ids(parsed)
	assert node_count(parsed) <= MAX_DOM_NODES
	assert 'wide-kept' in found
	assert 'wide-dropped' not in found


def test_downstream_tree_walks_stop_at_depth_cap():
	"""Walks of a captured tree share the depth cap with the parser.

	The deep branch is visited first. A walk that still descends to the leaf
	returns the leaf's file input or history element; a capped walk does not,
	and it still reaches the shallow sibling that follows the branch.
	"""
	root, nodes = build_element_chain(2000)
	nodes[31].children.append(DOMTextNode(text='MID_TEXT', is_visible=True, parent=nodes[31]))
	leaf = nodes[-1]
	leaf.children.append(DOMTextNode(text='LEAF_TEXT', is_visible=True, parent=leaf))

	text = root.get_all_text_till_next_clickable_element()
	assert 'MID_TEXT' in text
	assert 'LEAF_TEXT' not in text

	nodes[MAX_DOM_DEPTH - 1].attributes['id'] = 'at-cap'
	nodes[MAX_DOM_DEPTH].attributes['id'] = 'past-cap'
	nodes[MAX_DOM_DEPTH - 1].highlight_index = 1
	nodes[MAX_DOM_DEPTH].highlight_index = 2
	leaf.attributes.update({'type': 'file', 'id': 'deep-file'})
	leaf.tag_name = 'input'
	leaf.highlight_index = 9
	shallow_file = DOMElementNode(
		tag_name='input',
		xpath='//input',
		attributes={'type': 'file', 'id': 'shallow-file'},
		children=[],
		is_visible=True,
		parent=root,
		highlight_index=7,
	)
	root.children.append(shallow_file)

	rendered = root.clickable_elements_to_string(include_attributes=['id'])
	assert 'at-cap' in rendered
	assert 'past-cap' not in rendered
	assert 'deep-file' not in rendered

	serialized = ElementTreeSerializer.dom_element_node_to_json(root)
	blob = str(serialized)
	assert 'at-cap' in blob
	assert 'past-cap' not in blob
	assert 'deep-file' not in blob

	selector_map = DomService(page=MagicMock())._create_selector_map(root)
	assert 1 in selector_map
	assert 2 not in selector_map
	assert 7 in selector_map
	assert 9 not in selector_map

	upload = root.get_file_upload_element()
	assert upload is not None
	assert upload.attributes.get('id') == 'shallow-file'

	history_element = HistoryTreeProcessor.convert_dom_element_to_history_element(shallow_file)
	found = HistoryTreeProcessor.find_history_element_in_tree(history_element, root)
	assert found is shallow_file
	leaf_history = HistoryTreeProcessor.convert_dom_element_to_history_element(leaf)
	assert HistoryTreeProcessor.find_history_element_in_tree(leaf_history, root) is None


@pytest.mark.asyncio
async def test_agent_step_succeeds_on_a_small_page():
	async with capture_context() as context:
		page = await context.get_current_page()
		await page.set_content('<html><body><button id="go">Go</button></body></html>', wait_until='domcontentloaded')
		agent = Agent(
			task='Press the button',
			llm=_llm(),
			browser=context.browser,
			browser_context=context,
			use_vision=False,
			generate_gif=False,
			max_failures=3,
		)
		await done_step(agent)
		assert agent.consecutive_failures == 0


@pytest.mark.asyncio
async def test_agent_step_does_not_fail_on_a_deep_page():
	"""The first capture of a hostile page must not count toward stopping the run."""
	async with capture_context() as context:
		page = await context.get_current_page()
		await page.set_content(nested_elements(200), wait_until='domcontentloaded')
		agent = Agent(
			task='Read the page',
			llm=_llm(),
			browser=context.browser,
			browser_context=context,
			use_vision=False,
			generate_gif=False,
			max_failures=3,
		)
		await done_step(agent)
		assert agent.consecutive_failures == 0, agent._last_result
		assert agent._too_many_failures() is False


def _llm() -> MagicMock:
	llm = MagicMock()
	llm.model_name = 'placeholder-model'
	return llm
