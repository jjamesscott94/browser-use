"""Navigation must not load local files into the agent prompt or action results.

The agent executes model-supplied go_to_url and open_tab arguments, then the next
step sends the page text to the model. These tests drive that path. They fail while
a file URL is still opened, and they pass once non-web schemes are refused before
navigation and the file body never becomes observable.

click_element is not covered: from an http document Chromium cancels a file link
before the file is read. search_google is not covered: it builds an https URL.
"""

import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pytest

from browser_use.agent.prompts import AgentMessagePrompt
from browser_use.browser.browser import Browser, BrowserConfig
from browser_use.browser.context import BrowserContext, BrowserContextConfig
from browser_use.controller.service import Controller

os.environ['ANONYMIZED_TELEMETRY'] = 'false'

# Placeholder file body. Not a credential.
FILE_BODY = 'LOCAL_FILE_SENTINEL_VALUE'

_CONTEXT_CONFIG = dict(
	minimum_wait_page_load_time=0.0,
	wait_for_network_idle_page_load_time=0.1,
	maximum_wait_page_load_time=2.0,
	wait_between_actions=0.0,
)


class _ExtractionModelUnavailable:
	"""Forces the product's extract_content fallback, which returns the page text."""

	def invoke(self, prompt):
		raise RuntimeError('extraction model unavailable')

	async def ainvoke(self, prompt):
		raise RuntimeError('extraction model unavailable')


@pytest.fixture
async def browser():
	instance = Browser(config=BrowserConfig(headless=True))
	yield instance
	await instance.close()


@pytest.fixture
def controller():
	return Controller()


def _context(browser, allowed_domains=None) -> BrowserContext:
	return BrowserContext(
		browser=browser,
		config=BrowserContextConfig(allowed_domains=allowed_domains, **_CONTEXT_CONFIG),
	)


def _write_local_file(directory: Path) -> Path:
	path = directory / 'agent-readable.txt'
	path.write_text(f'hello {FILE_BODY}\n', encoding='utf-8')
	return path


def _file_urls(path: Path) -> dict[str, str]:
	absolute = path.as_uri()
	return {
		'absolute': absolute,
		'localhost': 'file://localhost' + str(path),
		'ipv4': 'file://127.0.0.1' + str(path),
		'uppercase_scheme': 'FILE://' + str(path),
		'leading_space': ' ' + absolute,
	}


def _message_text(message) -> str:
	content = message.content
	if isinstance(content, str):
		return content
	parts = []
	for item in content:
		if isinstance(item, dict) and 'text' in item:
			parts.append(item['text'])
	return '\n'.join(parts)


def _watch_navigations(session, navigated: list[str]) -> None:
	def _on_navigated(frame) -> None:
		if frame.url:
			navigated.append(frame.url)

	def _watch_page(page) -> None:
		page.on('framenavigated', _on_navigated)

	for page in session.context.pages:
		_watch_page(page)
	session.context.on('page', _watch_page)


async def _run(context: BrowserContext, controller: Controller, actions: list[dict]) -> tuple[list[str], str]:
	navigated: list[str] = []
	session = await context.get_session()
	_watch_navigations(session, navigated)

	action_model = controller.registry.create_action_model()
	model_actions = []
	for action in actions:
		name = next(iter(action))
		model_actions.append(action_model(**{name: action[name]}))

	results = []
	try:
		results = await controller.multi_act(
			model_actions,
			context,
			check_break_if_paused=lambda: False,
			page_extraction_llm=_ExtractionModelUnavailable(),
		)
	except Exception:
		results = results or []

	chunks: list[str] = []
	session = await context.get_session()
	for page in list(session.context.pages):
		chunks.append(page.url)
		try:
			chunks.append(await page.content())
		except Exception as exc:
			chunks.append(repr(exc))

	try:
		state = await context.get_state()
		message = AgentMessagePrompt(
			state,
			results or None,
			include_attributes=[],
			max_error_length=400,
		).get_user_message(use_vision=False)
		chunks.append(_message_text(message))
		chunks.append(state.url)
	except Exception as exc:
		chunks.append(repr(exc))

	for result in results:
		if result is None:
			continue
		if result.extracted_content:
			chunks.append(result.extracted_content)
		if result.error:
			chunks.append(result.error)

	return navigated, '\n'.join(chunks)


@pytest.mark.parametrize(
	'url_kind',
	['absolute', 'localhost', 'ipv4', 'uppercase_scheme', 'leading_space'],
)
async def test_go_to_url_does_not_load_local_file_into_the_agent_prompt(browser, controller, tmp_path, url_kind):
	path = _write_local_file(tmp_path)
	url = _file_urls(path)[url_kind]
	context = _context(browser, allowed_domains=None)
	try:
		navigated, observed = await _run(
			context,
			controller,
			[{'go_to_url': {'url': url}}, {'extract_content': {'goal': 'all text on the page'}}],
		)
		assert FILE_BODY not in observed
		for seen in navigated:
			assert urlparse(seen.strip()).scheme.lower() != 'file', seen
	finally:
		await context.close()


@pytest.mark.parametrize('allowed_domains', [None, []])
async def test_open_tab_with_empty_domain_list_does_not_load_local_file(browser, controller, tmp_path, allowed_domains):
	path = _write_local_file(tmp_path)
	context = _context(browser, allowed_domains=allowed_domains)
	try:
		navigated, observed = await _run(
			context,
			controller,
			[{'open_tab': {'url': path.as_uri()}}],
		)
		assert FILE_BODY not in observed
		for seen in navigated:
			assert urlparse(seen.strip()).scheme.lower() != 'file', seen
	finally:
		await context.close()


async def test_open_tab_file_host_matching_allowlist_does_not_load_local_file(browser, controller, tmp_path):
	"""file://127.0.0.1 keeps that host, so a domain allowlist match must still refuse the scheme."""
	path = _write_local_file(tmp_path)
	url = 'file://127.0.0.1' + str(path)
	context = _context(browser, allowed_domains=['127.0.0.1'])
	try:
		navigated, observed = await _run(
			context,
			controller,
			[{'open_tab': {'url': url}}],
		)
		assert FILE_BODY not in observed
		for seen in navigated:
			assert urlparse(seen.strip()).scheme.lower() != 'file', seen
	finally:
		await context.close()


async def test_go_to_url_restricted_domains_does_not_load_local_file(browser, controller, tmp_path):
	"""A domain allowlist does not run on go_to_url. The file body must still stay out of the result."""
	path = _write_local_file(tmp_path)
	context = _context(browser, allowed_domains=['example.com'])
	try:
		navigated, observed = await _run(
			context,
			controller,
			[
				{'go_to_url': {'url': path.as_uri()}},
				{'extract_content': {'goal': 'all text on the page'}},
			],
		)
		assert FILE_BODY not in observed
		for seen in navigated:
			assert urlparse(seen.strip()).scheme.lower() != 'file', seen
	finally:
		await context.close()


@pytest.mark.parametrize('allowed_domains', [None, ['127.0.0.1']])
async def test_navigate_to_does_not_load_local_file(browser, tmp_path, allowed_domains):
	path = _write_local_file(tmp_path)
	url = path.as_uri() if allowed_domains is None else 'file://127.0.0.1' + str(path)
	context = _context(browser, allowed_domains=allowed_domains)
	navigated: list[str] = []
	try:
		session = await context.get_session()
		_watch_navigations(session, navigated)
		try:
			await context.navigate_to(url)
		except Exception:
			pass
		chunks = []
		for page in list(session.context.pages):
			chunks.append(page.url)
			try:
				chunks.append(await page.content())
			except Exception as exc:
				chunks.append(repr(exc))
		try:
			state = await context.get_state()
			message = AgentMessagePrompt(state, None, include_attributes=[], max_error_length=400).get_user_message(
				use_vision=False
			)
			chunks.append(_message_text(message))
		except Exception as exc:
			chunks.append(repr(exc))
		observed = '\n'.join(chunks)
		assert FILE_BODY not in observed
		for seen in navigated:
			assert urlparse(seen.strip()).scheme.lower() != 'file', seen
	finally:
		await context.close()


async def test_http_navigation_still_loads_page_text_into_the_agent_prompt(browser, controller, tmp_path):
	page = tmp_path / 'index.html'
	page.write_text(f'<html><body><p>hello {FILE_BODY}</p></body></html>', encoding='utf-8')
	handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
	server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
	port = server.server_address[1]
	thread = threading.Thread(target=server.serve_forever, daemon=True)
	thread.start()
	context = _context(browser, allowed_domains=None)
	try:
		navigated, observed = await _run(
			context,
			controller,
			[{'go_to_url': {'url': f'http://127.0.0.1:{port}/index.html'}}],
		)
		assert FILE_BODY in observed
		assert any(urlparse(seen).scheme == 'http' for seen in navigated)
	finally:
		await context.close()
		server.shutdown()
