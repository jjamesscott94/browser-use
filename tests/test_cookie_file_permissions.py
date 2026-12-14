"""Session cookies written for cookies_file must not be readable by other accounts.

The operator enables cookie persistence by setting BrowserContextConfig.cookies_file.
save_cookies() (also used on shutdown via close(), and scheduled from get_state())
writes the full jar, including HttpOnly cookies. These tests use a permissive umask
and a directory other accounts can traverse, which is the shared-host case.
"""

import json
import os
import stat
import subprocess
import tempfile
from contextlib import contextmanager

import pytest

from browser_use.browser.context import BrowserContext, BrowserContextConfig, BrowserSession

# Obvious placeholder. Not a credential.
SESSION_COOKIE_NAME = 'session'
SESSION_COOKIE_VALUE = 'placeholder-session-value'


def _http_only_session_cookie() -> dict:
	return {
		'name': SESSION_COOKIE_NAME,
		'value': SESSION_COOKIE_VALUE,
		'domain': 'example.test',
		'path': '/',
		'expires': -1,
		'httpOnly': True,
		'secure': True,
		'sameSite': 'Lax',
	}


class _CookieJar:
	"""Stand-in for the Playwright context cookie list save_cookies() consumes.

	BrowserContext.cookies() with no URL filter returns every cookie the browser
	holds, including httpOnly, and does not redact values. This jar returns that
	same record so the file write can run without launching a browser.
	"""

	def __init__(self, cookies: list[dict]):
		self._cookies = cookies

	async def cookies(self, urls=None):
		del urls
		return list(self._cookies)

	async def close(self, reason=None):
		del reason
		return None


@contextmanager
def _permissive_umask():
	"""Force the process mask to allow every permission bit.

	A fix that only inherits the ambient umask must still fail here.
	"""
	previous = os.umask(0)
	try:
		yield
	finally:
		os.umask(previous)


def _shared_anchor() -> str:
	"""Directory other local accounts can traverse, like a shared working directory."""
	anchor = tempfile.mkdtemp(prefix='cookie-perm-')
	os.chmod(anchor, 0o755)
	return anchor


def _context(cookie_path: str) -> BrowserContext:
	context = BrowserContext(
		browser=object(),
		config=BrowserContextConfig(cookies_file=cookie_path),
	)
	context.session = BrowserSession(
		context=_CookieJar([_http_only_session_cookie()]),
		current_page=None,
		cached_state=None,
	)
	return context


def _owner_can_read_session(path: str) -> bool:
	with open(path, encoding='utf-8') as handle:
		cookies = json.load(handle)
	return any(
		cookie.get('name') == SESSION_COOKIE_NAME
		and cookie.get('value') == SESSION_COOKIE_VALUE
		and cookie.get('httpOnly') is True
		for cookie in cookies
	)


def _file_grants_other_accounts(path: str) -> bool:
	"""True when group or other permission bits let a non-owner open the file."""
	mode = os.stat(path).st_mode
	return bool(mode & (stat.S_IRWXG | stat.S_IRWXO))


def _other_account_stdout(path: str) -> bytes:
	"""Read the file as a different local account (nobody)."""
	completed = subprocess.run(
		['sudo', '-n', '-u', 'nobody', 'cat', '--', path],
		capture_output=True,
		check=False,
	)
	if completed.returncode == 0:
		return completed.stdout
	return b''


def _assert_session_persisted_for_owner_only(path: str) -> None:
	assert _owner_can_read_session(path)
	assert SESSION_COOKIE_VALUE.encode() not in _other_account_stdout(path)
	assert not _file_grants_other_accounts(path)


@pytest.mark.asyncio
async def test_save_cookies_hides_session_from_other_accounts():
	"""A new cookie file in a traversable directory stays owner-only under umask 0."""
	anchor = _shared_anchor()
	cookie_path = os.path.join(anchor, 'cookies.json')
	context = _context(cookie_path)

	with _permissive_umask():
		await context.save_cookies()

	_assert_session_persisted_for_owner_only(cookie_path)


@pytest.mark.asyncio
async def test_save_cookies_hides_session_when_parents_are_created():
	"""Parents created during the save must not leave the jar readable by others."""
	anchor = _shared_anchor()
	cookie_path = os.path.join(anchor, 'agent', 'state', 'cookies.json')
	context = _context(cookie_path)

	with _permissive_umask():
		await context.save_cookies()

	_assert_session_persisted_for_owner_only(cookie_path)


@pytest.mark.asyncio
async def test_save_cookies_tightens_an_existing_world_readable_file():
	"""Rewriting a cookie file must not keep a mode other accounts can read."""
	anchor = _shared_anchor()
	cookie_path = os.path.join(anchor, 'cookies.json')
	with open(cookie_path, 'w', encoding='utf-8') as handle:
		json.dump([{'name': 'old', 'value': 'placeholder-old', 'httpOnly': False}], handle)
	os.chmod(cookie_path, 0o644)
	context = _context(cookie_path)

	with _permissive_umask():
		await context.save_cookies()

	_assert_session_persisted_for_owner_only(cookie_path)


@pytest.mark.asyncio
async def test_close_persists_session_hidden_from_other_accounts():
	"""Shutdown writes the same jar and must leave it owner-only."""
	anchor = _shared_anchor()
	cookie_path = os.path.join(anchor, 'cookies.json')
	context = _context(cookie_path)

	with _permissive_umask():
		await context.close()

	_assert_session_persisted_for_owner_only(cookie_path)
