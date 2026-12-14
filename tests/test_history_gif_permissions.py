"""Session recordings must not be readable by another local user.

A default agent run writes a history GIF in the working directory. That file
holds a frame of the task text and a screenshot of each step. These tests run
that path with the usual permissive umask inside a directory other local users
can enter, then try to read the result as a different user who shares the
file's group. They fail while that user can still recover the page screenshots.
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault('ANONYMIZED_TELEMETRY', 'false')

from browser_use.agent.service import Agent
from browser_use.agent.views import ActionResult, AgentHistory
from browser_use.browser.views import BrowserStateHistory

# A local account that is not the process owner. The reader also joins the
# file's group so a group-readable recording still counts as exposure.
_OTHER_UID = 65534
_PAGE_COLORS = ((255, 0, 0), (0, 0, 255))


class _DummyLLM:
	model_name = 'dummy-model'


class _DummyBrowser:
	pass


def _png(color: tuple[int, int, int]) -> bytes:
	image = Image.new('RGB', (120, 80), color)
	buffer = io.BytesIO()
	image.save(buffer, format='PNG')
	return buffer.getvalue()


def _history_item(png: bytes) -> AgentHistory:
	return AgentHistory(
		model_output=None,
		result=[ActionResult(extracted_content='finished', is_done=True)],
		state=BrowserStateHistory(
			url='https://bank.example/account',
			title='Account',
			tabs=[],
			interacted_element=[None],
			screenshot=base64.b64encode(png).decode('ascii'),
		),
	)


def _agent(task: str) -> Agent:
	return Agent(
		task=task,
		llm=_DummyLLM(),
		browser=_DummyBrowser(),
		browser_context=_DummyBrowser(),
	)


def _shared_workdir() -> Path:
	"""Directory other local users can traverse, like a 0755 project checkout."""
	work = Path(tempfile.mkdtemp(prefix='history-gif-', dir='/tmp'))
	os.chmod(work, 0o755)
	probe = subprocess.run(
		['sudo', '-n', '-u', 'nobody', 'test', '-x', str(work)],
		capture_output=True,
	)
	if probe.returncode != 0:
		shutil.rmtree(work, ignore_errors=True)
		pytest.fail(f'shared workdir is not traversable by another user: {probe.stderr.decode()}')
	return work


def _read_as_other_local_user(path: Path) -> bytes | None:
	"""Return the file bytes if a different local user can read them.

	The reader is not the owner. It is placed in the file's group before
	dropping to an unprivileged uid, which is what the kernel allows a
	same-group account to do.
	"""
	script = (
		'import os, sys\n'
		'path, uid, gid = sys.argv[1:]\n'
		'os.setgroups([int(gid)])\n'
		'os.setgid(int(gid))\n'
		'os.setuid(int(uid))\n'
		'try:\n'
		'    sys.stdout.buffer.write(open(path, "rb").read())\n'
		'except PermissionError:\n'
		'    sys.exit(1)\n'
	)
	result = subprocess.run(
		[
			'sudo',
			'-n',
			sys.executable,
			'-c',
			script,
			str(path),
			str(_OTHER_UID),
			str(path.stat().st_gid),
		],
		capture_output=True,
	)
	if result.returncode == 0:
		return result.stdout
	denied = b'PermissionError' in result.stderr or b'Permission denied' in result.stderr
	if denied:
		return None
	raise AssertionError(
		f'could not check whether another local user can read {path}: {result.stderr.decode()}'
	)


def _exposes_session(blob: bytes, payloads: list[bytes], colors: tuple[tuple[int, int, int], ...]) -> bool:
	for payload in payloads:
		if payload in blob or base64.b64encode(payload) in blob:
			return True
	try:
		image = Image.open(io.BytesIO(blob))
	except Exception:
		return False
	frame = 0
	while True:
		image.seek(frame)
		rgb = image.convert('RGB')
		total = rgb.size[0] * rgb.size[1]
		colors_found = rgb.getcolors(total) or []
		for count, color in colors_found:
			if color in colors and count > total * 0.9:
				return True
		frame += 1
		try:
			image.seek(frame)
		except EOFError:
			return False


def _assert_no_readable_session(work: Path, payloads: list[bytes]) -> None:
	leaked = []
	for path in work.rglob('*'):
		if not path.is_file():
			continue
		blob = _read_as_other_local_user(path)
		if blob is not None and _exposes_session(blob, payloads, _PAGE_COLORS):
			leaked.append(f'{path} mode={oct(path.stat().st_mode & 0o777)}')
	assert not leaked, (
		'another local user read the session recording (task text and page screenshots) '
		f'from a directory they can enter: {leaked}'
	)


def _record_pages(agent: Agent) -> list[bytes]:
	payloads = [_png(color) for color in _PAGE_COLORS]
	for payload in payloads:
		agent.history.history.append(_history_item(payload))
	return payloads


@pytest.fixture
def shared_workdir():
	work = _shared_workdir()
	previous = os.getcwd()
	previous_umask = os.umask(0o022)
	os.chdir(work)
	try:
		yield work
	finally:
		os.umask(previous_umask)
		os.chdir(previous)
		shutil.rmtree(work, ignore_errors=True)


async def test_default_run_does_not_leave_session_recording_readable_by_other_local_users(shared_workdir):
	"""Finishing a default run must not leave the visited pages readable by another local user."""
	task = 'Open the signed-in account page and read the balance shown there'
	agent = _agent(task)
	assert agent.generate_gif is True
	payloads = _record_pages(agent)
	# The run ends before another step. The history GIF is written from the
	# same finally path a finished task uses.
	agent._stopped = True
	await agent.run(1)
	_assert_no_readable_session(shared_workdir, payloads)


def test_create_history_gif_does_not_leave_session_recording_readable_by_other_local_users(shared_workdir):
	"""create_history_gif must not leave the same recording readable, including an explicit path."""
	agent = _agent('Open the signed-in account page and read the balance shown there')
	payloads = _record_pages(agent)
	output = shared_workdir / 'session-recording.gif'
	agent.create_history_gif(output_path=str(output))
	_assert_no_readable_session(shared_workdir, payloads)
