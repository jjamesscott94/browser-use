"""Sensitive values must not reach a model call that bypasses chat history.

These tests fail while output validation and page extraction send page text,
included element attributes, and model replies without the sensitive-data
replacement. They pass once those calls use the same replacement as chat
history and stored action results are replaced before they are kept.
"""

import os

os.environ['ANONYMIZED_TELEMETRY'] = 'false'

from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field

from browser_use.agent.service import Agent
from browser_use.browser.browser import Browser, BrowserConfig
from browser_use.browser.context import BrowserContext, BrowserContextConfig

# Obvious placeholder standing in for an operator-configured sensitive value.
SENSITIVE_VALUE = 'PLACEHOLDERSECRET'
SENSITIVE_KEY = 'accountsecret'
REDACTED = f'<secret>{SENSITIVE_KEY}</secret>'

PAGE_HTML = f"""
<html>
<head><title>Account</title></head>
<body>
<p id="shown">{SENSITIVE_VALUE}</p>
<input id="prefilled" type="text" name="token" value="{SENSITIVE_VALUE}" />
</body>
</html>
"""


def _message_text(messages: list[BaseMessage]) -> str:
	parts: list[str] = []
	for message in messages:
		content = message.content
		if isinstance(content, str):
			parts.append(content)
		elif isinstance(content, list):
			for item in content:
				if isinstance(item, dict) and item.get('type') == 'text':
					parts.append(str(item.get('text', '')))
	return '\n'.join(parts)


class ScriptedChatModel(BaseChatModel):
	"""Returns a fixed agent action and records validator requests."""

	model_config = ConfigDict(arbitrary_types_allowed=True)

	action_name: str = 'done'
	validator_texts: list[str] = Field(default_factory=list)
	agent_texts: list[str] = Field(default_factory=list)

	@property
	def _llm_type(self) -> str:
		return 'scripted'

	def _generate(
		self,
		messages: list[BaseMessage],
		stop: list[str] | None = None,
		run_manager: Any = None,
		**kwargs: Any,
	) -> ChatResult:
		message = messages[-1]
		return ChatResult(generations=[ChatGeneration(message=message)])

	def with_structured_output(self, schema: Any, *, include_raw: bool = False, **kwargs: Any):
		parent = self

		class Bound:
			async def ainvoke(self, messages: list[BaseMessage], **kw: Any) -> dict[str, Any]:
				text = _message_text(messages)
				fields = getattr(schema, 'model_fields', {})
				if 'is_valid' in fields and 'reason' in fields:
					parent.validator_texts.append(text)
					parsed = schema(is_valid=False, reason=f'The page shows {SENSITIVE_VALUE}')
					return {'parsed': parsed, 'raw': None}
				parent.agent_texts.append(text)
				if parent.action_name == 'extract_content':
					action = {'extract_content': {'goal': 'Summarize the visible account page'}}
				else:
					action = {'done': {'text': 'finished'}}
				parsed = schema(
					current_state={
						'page_summary': 'The account page is open',
						'evaluation_previous_goal': 'Opened the page',
						'memory': 'The page is open',
						'next_goal': 'Finish',
					},
					action=[action],
				)
				return {'parsed': parsed, 'raw': None}

		return Bound()


class ExtractionModel:
	"""Stand-in for the page-extraction model. Records the prompt it is given."""

	def __init__(self, fail: bool = False) -> None:
		self.fail = fail
		self.prompts: list[str] = []

	def invoke(self, prompt: str, **kwargs: Any):
		self.prompts.append(prompt if isinstance(prompt, str) else str(prompt))
		if self.fail:
			raise RuntimeError('extraction failed')

		class Reply:
			content = f'The page contains {SENSITIVE_VALUE}'

		return Reply()


class RecordingAgent(Agent):
	def __init__(self, *args: Any, **kwargs: Any) -> None:
		super().__init__(*args, **kwargs)
		self.stored_validator_results: list[str] = []

	async def _validate_output(self) -> bool:
		seen = len(self.llm.validator_texts)  # type: ignore[attr-defined]
		valid = await super()._validate_output()
		if len(self.llm.validator_texts) > seen:  # type: ignore[attr-defined]
			for item in self._last_result or []:
				if item.extracted_content:
					self.stored_validator_results.append(item.extracted_content)
		return valid


async def _open_page():
	browser = Browser(config=BrowserConfig(headless=True))
	context = BrowserContext(
		browser=browser,
		config=BrowserContextConfig(
			minimum_wait_page_load_time=0,
			wait_for_network_idle_page_load_time=0.1,
			maximum_wait_page_load_time=2,
			wait_between_actions=0,
		),
	)
	page = await context.get_current_page()
	await page.set_content(PAGE_HTML)
	return browser, context


def _assert_redacted(label: str, text: str) -> None:
	assert SENSITIVE_VALUE not in text, f'{label} still contains the sensitive value'
	assert REDACTED in text, f'{label} was not passed through sensitive-data replacement'


@pytest.mark.asyncio
@pytest.mark.parametrize('use_vision', [True, False])
async def test_output_validation_redacts_page_text_attributes_and_reply(use_vision: bool):
	"""A finished run with output validation must not send or store the sensitive value.

	The page shows the value as text and in an input value attribute. Chat history
	already replaces that value. The validator request and the action result it
	writes have to do the same, including when the reply repeats the value.
	"""
	browser, context = await _open_page()
	try:
		state = await context.get_state()
		summary = state.element_tree.clickable_elements_to_string()
		# Default include_attributes is what the agent uses; value is one of them.
		summary_with_attributes = state.element_tree.clickable_elements_to_string(
			include_attributes=[
				'title',
				'type',
				'name',
				'role',
				'tabindex',
				'aria-label',
				'placeholder',
				'value',
				'alt',
				'aria-expanded',
			]
		)
		assert SENSITIVE_VALUE in summary
		assert f'value="{SENSITIVE_VALUE}"' in summary_with_attributes

		llm = ScriptedChatModel()
		agent = RecordingAgent(
			task='Read the account page and finish',
			llm=llm,
			browser=browser,
			browser_context=context,
			validate_output=True,
			use_vision=use_vision,
			generate_gif=False,
			sensitive_data={SENSITIVE_KEY: SENSITIVE_VALUE},
		)
		history = await agent.run(max_steps=2)
	finally:
		await context.close()
		await browser.close()

	assert llm.validator_texts, 'output validation did not call the model'
	assert llm.agent_texts, 'the agent step did not call the model'
	for text in llm.agent_texts:
		_assert_redacted('chat history sent to the agent model', text)
	for text in llm.validator_texts:
		_assert_redacted('output validation request', text)
	assert agent.stored_validator_results, 'validator reply was not stored as an action result'
	for text in agent.stored_validator_results:
		assert 'The output is not yet correct.' in text
		_assert_redacted('stored validator action result', text)
	for text in history.extracted_content():
		assert SENSITIVE_VALUE not in text


@pytest.mark.asyncio
async def test_extract_content_redacts_page_text_and_model_reply():
	"""extract_content sends page text to its model and stores the reply on the run."""
	browser, context = await _open_page()
	try:
		llm = ScriptedChatModel(action_name='extract_content')
		extraction = ExtractionModel()
		agent = Agent(
			task='Summarize the account page',
			llm=llm,
			browser=browser,
			browser_context=context,
			page_extraction_llm=extraction,
			validate_output=False,
			use_vision=False,
			generate_gif=False,
			sensitive_data={SENSITIVE_KEY: SENSITIVE_VALUE},
		)
		history = await agent.run(max_steps=1)
	finally:
		await context.close()
		await browser.close()

	assert extraction.prompts, 'extract_content did not call the extraction model'
	for prompt in extraction.prompts:
		_assert_redacted('extract_content model request', prompt)
	extracted = history.extracted_content()
	assert extracted, 'extract_content result was not stored on the run'
	for text in extracted:
		_assert_redacted('stored extract_content result', text)


@pytest.mark.asyncio
async def test_extract_content_error_redacts_page_text_in_result():
	"""If extraction raises, the page text stored on the action result is still replaced."""
	browser, context = await _open_page()
	try:
		llm = ScriptedChatModel(action_name='extract_content')
		extraction = ExtractionModel(fail=True)
		agent = Agent(
			task='Summarize the account page',
			llm=llm,
			browser=browser,
			browser_context=context,
			page_extraction_llm=extraction,
			validate_output=False,
			use_vision=False,
			generate_gif=False,
			sensitive_data={SENSITIVE_KEY: SENSITIVE_VALUE},
		)
		history = await agent.run(max_steps=1)
	finally:
		await context.close()
		await browser.close()

	assert extraction.prompts, 'extract_content did not call the extraction model'
	for prompt in extraction.prompts:
		_assert_redacted('extract_content model request', prompt)
	extracted = history.extracted_content()
	assert extracted, 'extract_content error result was not stored on the run'
	for text in extracted:
		_assert_redacted('stored extract_content error result', text)
