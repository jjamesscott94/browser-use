"""The history GIF holds the task text and page screenshots, so it must be owner-only."""

from __future__ import annotations

import base64
import io
import os
import stat
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault('ANONYMIZED_TELEMETRY', 'false')

from browser_use.agent.service import Agent
from browser_use.agent.views import ActionResult, AgentHistory
from browser_use.browser.views import BrowserStateHistory


class _DummyLLM:
	model_name = 'dummy-model'


class _DummyBrowser:
	pass


def _screenshot(color: tuple[int, int, int]) -> str:
	buffer = io.BytesIO()
	Image.new('RGB', (120, 80), color).save(buffer, format='PNG')
	return base64.b64encode(buffer.getvalue()).decode('ascii')


def _agent() -> Agent:
	agent = Agent(
		task='Open the account page',
		llm=_DummyLLM(),
		browser=_DummyBrowser(),
		browser_context=_DummyBrowser(),
	)
	for color in ((255, 0, 0), (0, 0, 255)):
		agent.history.history.append(
			AgentHistory(
				model_output=None,
				result=[ActionResult(extracted_content='finished', is_done=True)],
				state=BrowserStateHistory(
					url='https://example.com/account',
					title='Account',
					tabs=[],
					interacted_element=[None],
					screenshot=_screenshot(color),
				),
			)
		)
	return agent


def _assert_owner_only(path: Path) -> None:
	st = os.lstat(path)
	assert stat.S_ISREG(st.st_mode)
	assert st.st_uid == os.getuid()
	assert st.st_mode & 0o077 == 0, oct(st.st_mode & 0o777)


@pytest.fixture
def permissive_umask(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	previous = os.umask(0o000)
	try:
		yield tmp_path
	finally:
		os.umask(previous)


async def test_default_run_writes_owner_only_gif(permissive_umask):
	agent = _agent()
	assert agent.generate_gif is True
	agent._stopped = True
	await agent.run(1)
	gif = permissive_umask / 'agent_history.gif'
	_assert_owner_only(gif)
	assert Image.open(gif).n_frames >= 2


def test_explicit_path_is_owner_only(permissive_umask):
	output = permissive_umask / 'recording.gif'
	_agent().create_history_gif(output_path=str(output))
	_assert_owner_only(output)
	assert not [p for p in permissive_umask.iterdir() if p.name.endswith('.tmp')]


def test_existing_readable_file_is_replaced_not_reused(permissive_umask):
	output = permissive_umask / 'agent_history.gif'
	output.write_bytes(b'')
	os.chmod(output, 0o666)
	before = os.stat(output).st_ino
	_agent().create_history_gif(output_path=str(output))
	_assert_owner_only(output)
	assert os.stat(output).st_ino != before


def test_planted_symlink_is_not_written_through(permissive_umask):
	target = permissive_umask / 'readable-target'
	target.write_bytes(b'')
	os.chmod(target, 0o666)
	link = permissive_umask / 'agent_history.gif'
	link.symlink_to(target)
	_agent().create_history_gif(output_path=str(link))
	_assert_owner_only(link)
	assert target.stat().st_size == 0
