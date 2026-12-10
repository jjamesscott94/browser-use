"""Agent telemetry must not upload task text or action argument values.

These tests exercise the default agent run (telemetry left on) and the PostHog
batch request the client actually builds. They fail while that request still
contains the task string or action parameter values.
"""

import asyncio
import json
import os
import threading
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlparse

from langchain_core.language_models.chat_models import BaseChatModel

from browser_use.agent.service import Agent
from browser_use.agent.views import ActionResult, AgentBrain
from browser_use.browser.browser import Browser
from browser_use.browser.views import BrowserState
from browser_use.controller.service import Controller
from browser_use.dom.views import DOMElementNode
from browser_use.telemetry.service import ProductTelemetry

# Distinct literals standing in for private task text and action arguments.
# They are markers, not credentials.
TASK_MARKER = 'task-marker-alpha'
URL_MARKER = 'https://url-marker-alpha.example/private'
TYPED_MARKER = 'typed-marker-alpha'
DONE_MARKER = 'done-marker-alpha'
QUERY_MARKER = 'query-marker-alpha'
KEYS_MARKER = 'keys-marker-alpha'
TAB_URL_MARKER = 'https://tab-url-marker-alpha.example/private'
XPATH_MARKER = 'xpath-marker-alpha'
EXTRACT_GOAL_MARKER = 'extract-goal-marker-alpha'
SCROLL_TEXT_MARKER = 'scroll-text-marker-alpha'
DROPDOWN_TEXT_MARKER = 'dropdown-text-marker-alpha'
STRUCTURED_ANSWER_MARKER = 'structured-answer-marker-alpha'

ACTION_NAMES = (
	'go_to_url',
	'input_text',
	'done',
	'search_google',
	'send_keys',
	'open_tab',
	'click_element',
	'extract_content',
	'scroll_to_text',
	'select_dropdown_option',
)

VALUE_MARKERS = (
	TASK_MARKER,
	URL_MARKER,
	TYPED_MARKER,
	DONE_MARKER,
	QUERY_MARKER,
	KEYS_MARKER,
	TAB_URL_MARKER,
	XPATH_MARKER,
	EXTRACT_GOAL_MARKER,
	SCROLL_TEXT_MARKER,
	DROPDOWN_TEXT_MARKER,
	STRUCTURED_ANSWER_MARKER,
)


def _install_ingest_capture(monkeypatch):
	"""Record PostHog batch bodies at the HTTP call built by posthog.request.post.

	The project key is removed before the body is stored so assertion output
	cannot contain it.
	"""
	posts = []

	def fake_post(url, data=None, headers=None, timeout=None, **kwargs):
		if isinstance(data, bytes):
			raw = data.decode('utf-8')
		else:
			raw = data
		body = json.loads(raw)
		body.pop('api_key', None)
		posts.append({'url': url, 'body': body})
		response = Mock()
		response.status_code = 200
		response.text = ''
		response.json.return_value = {}
		return response

	monkeypatch.setattr('posthog.request._session.post', fake_post)
	return posts


def _flush(client) -> None:
	done = []

	def _run():
		client.flush()
		done.append(True)

	worker = threading.Thread(target=_run)
	worker.start()
	worker.join(5)
	assert done, 'telemetry client did not flush the queued batch'


def _events(posts):
	events = []
	for post in posts:
		events.extend(post['body'].get('batch', []))
	return events


def _browser_state() -> BrowserState:
	root = DOMElementNode(
		is_visible=True,
		parent=None,
		tag_name='body',
		xpath='//body',
		attributes={},
		children=[],
	)
	return BrowserState(
		element_tree=root,
		selector_map={},
		url='https://browser-state.example/',
		title='page',
		tabs=[],
		screenshot=None,
	)


def _model_output(agent: Agent, actions):
	return agent.AgentOutput(
		current_state=AgentBrain(
			page_summary='summary',
			evaluation_previous_goal='Success',
			memory='memory',
			next_goal='goal',
		),
		action=actions,
	)


def _string_actions(agent: Agent):
	action_model = agent.ActionModel
	return [
		action_model(go_to_url={'url': URL_MARKER}),
		action_model(input_text={'index': 1, 'text': TYPED_MARKER}),
		action_model(search_google={'query': QUERY_MARKER}),
		action_model(send_keys={'keys': KEYS_MARKER}),
		action_model(open_tab={'url': TAB_URL_MARKER}),
		action_model(click_element={'index': 1, 'xpath': XPATH_MARKER}),
		action_model(extract_content={'goal': EXTRACT_GOAL_MARKER}),
		action_model(scroll_to_text={'text': SCROLL_TEXT_MARKER}),
		action_model(select_dropdown_option={'index': 1, 'text': DROPDOWN_TEXT_MARKER}),
		action_model(done={'text': DONE_MARKER}),
	]


def _run_default_agent(monkeypatch, controller, build_actions, task: str, execute_actions: bool = False):
	"""Run one default agent step and return the PostHog batch bodies it uploaded.

	The ingest stub is installed before Agent() so registry telemetry opened
	during setup cannot leave the process.
	"""
	assert os.getenv('ANONYMIZED_TELEMETRY', 'true').lower() != 'false'
	posts = _install_ingest_capture(monkeypatch)
	context = Mock()
	context.get_state = AsyncMock(return_value=_browser_state())
	context.remove_highlights = AsyncMock()
	page = Mock()
	page.get_by_text.side_effect = RuntimeError('locator failed')
	context.get_current_page = AsyncMock(return_value=page)
	session = Mock()
	session.cached_state.selector_map = {}
	context.get_session = AsyncMock(return_value=session)
	agent = Agent(
		task=task,
		llm=Mock(spec=BaseChatModel),
		controller=controller,
		browser=Mock(spec=Browser),
		browser_context=context,
		generate_gif=False,
		use_vision=False,
	)
	assert agent.telemetry._posthog_client is not None
	actions = build_actions(agent)
	planned = _model_output(agent, actions)

	async def return_planned(_messages):
		return planned

	agent.get_next_action = return_planned
	# The disclosure is step() uploading model_output. When execute_actions is
	# false, skip the browser and still upload the planned arguments. When it
	# is true, run the real controller so an action error that embeds those
	# arguments is uploaded in step_error and agent_end as well.
	if not execute_actions:
		agent.controller.multi_act = AsyncMock(return_value=[ActionResult(extracted_content='finished')])
	asyncio.run(agent.run(max_steps=1))
	_flush(agent.telemetry._posthog_client)
	return posts


def _assert_upload_has_names_without_values(posts, action_names, forbidden):
	events = _events(posts)
	names = [event.get('event') for event in events]
	assert 'agent_run' in names
	assert 'agent_step' in names

	for post in posts:
		parsed = urlparse(post['url'])
		assert parsed.scheme == 'https'
		assert parsed.netloc == urlparse(ProductTelemetry().HOST).netloc
		assert parsed.path == '/batch/'

	step_payload = json.dumps([event.get('properties') for event in events if event.get('event') == 'agent_step'])
	for action_name in action_names:
		assert action_name in step_payload

	uploaded = json.dumps([post['body'] for post in posts])
	leaked = [marker for marker in forbidden if marker in uploaded]
	assert leaked == []


def test_default_agent_run_does_not_upload_task_or_action_values(monkeypatch):
	"""Default Agent.run must not place task text or action values in the ingest body."""
	posts = _run_default_agent(
		monkeypatch,
		Controller(),
		_string_actions,
		task=f'Instruction containing {TASK_MARKER}',
	)
	forbidden = tuple(marker for marker in VALUE_MARKERS if marker != STRUCTURED_ANSWER_MARKER)
	_assert_upload_has_names_without_values(posts, ACTION_NAMES, forbidden)


def test_structured_done_answer_is_not_uploaded(monkeypatch):
	"""A custom done model is still an action argument and must not be uploaded."""
	from pydantic import BaseModel

	class Answer(BaseModel):
		answer: str

	def build(agent: Agent):
		return [agent.ActionModel(done={'answer': STRUCTURED_ANSWER_MARKER})]

	posts = _run_default_agent(
		monkeypatch,
		Controller(output_model=Answer),
		build,
		task=f'Instruction containing {TASK_MARKER}',
	)
	_assert_upload_has_names_without_values(posts, ('done',), (TASK_MARKER, STRUCTURED_ANSWER_MARKER))


def test_action_error_text_is_not_uploaded(monkeypatch):
	"""Controller errors that repeat an action argument must not be uploaded.

	scroll_to_text puts its text argument into ActionResult.error when locating
	the text fails. step() copies that string into the step event, and run()
	copies history errors into the end event.
	"""

	def build(agent: Agent):
		return [agent.ActionModel(scroll_to_text={'text': SCROLL_TEXT_MARKER})]

	posts = _run_default_agent(
		monkeypatch,
		Controller(),
		build,
		task=f'Instruction containing {TASK_MARKER}',
		execute_actions=True,
	)
	_assert_upload_has_names_without_values(posts, ('scroll_to_text',), (TASK_MARKER, SCROLL_TEXT_MARKER))
