"""Public examples must not embed account credentials in agent tasks.

The shopping example builds a task string and passes it to Agent, which copies
that string into the model prompt through MessageManager. These tests fail
while that published task still contains an account email or password. They
pass once those values are gone from the example source and the task text the
agent receives, and are loaded from the environment or a sensitive-data map
whose values are not written into the repository.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from langchain_core.messages import HumanMessage

from browser_use.agent.message_manager.service import MessageManager
from browser_use.agent.prompts import SystemPrompt

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / 'examples'
SHOPPING = EXAMPLES / 'use-cases' / 'shopping.py'

EMAIL_RE = re.compile(r'(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})')
PASSWORD_RE = re.compile(
	r'(?i)(?:^|[^A-Za-z0-9_])(?:password|passwd|pwd)\s*(?:is|=|:)\s*[:]*\s*([^\s\'"`,;<>]{8,})'
)
SECRET_NAME_RE = re.compile(r'(?i)(password|passwd|pwd)')
PLACEHOLDER_DOMAINS = {
	'example.com',
	'example.org',
	'example.net',
	'example.edu',
	'test.com',
	'localhost',
	'invalid',
}
PLACEHOLDER_LOCALS = {
	'your_email',
	'email',
	'user',
	'username',
	'foo',
	'bar',
	'test',
	'recipient',
	'name',
	'someone',
	'you',
	'me',
}


def _line(text: str, offset: int) -> int:
	return text.count('\n', 0, offset) + 1


def _is_placeholder_email(email: str) -> bool:
	local, _, domain = email.rpartition('@')
	local_l = local.lower()
	if domain.lower() in PLACEHOLDER_DOMAINS:
		return True
	if local_l in PLACEHOLDER_LOCALS or local_l.startswith(('your_', 'example', 'placeholder', 'test')):
		return True
	return False


def _is_placeholder_secret(value: str) -> bool:
	stripped = value.strip().strip('\'"')
	if not stripped:
		return True
	lower = stripped.lower()
	if lower in {
		'password',
		'passwd',
		'secret',
		'changeme',
		'placeholder',
		'todo',
		'fixme',
		'test',
		'fake',
		'none',
		'null',
		'xxx',
		'xxxx',
		'xxxxx',
		'your_password',
		'your_app_password',
		'my_x_password',
		'my_x_name',
		'sk-...',
	}:
		return True
	if lower.startswith(('your_', 'my_x_', 'example', 'placeholder', '<secret>', '${', 'os.environ', 'env.')):
		return True
	if set(lower) <= set('x*'):
		return True
	if any(mark in stripped for mark in '<>{}'):
		return True
	return False


def source_leaks(path: Path) -> list[tuple[str, int, str]]:
	"""Return (relative path, line, kind) for hardcoded account secrets.

	Kind is 'email' or 'password'. Matched secret text is not returned.
	"""
	text = path.read_text(encoding='utf-8')
	relative = str(path.relative_to(REPO_ROOT))
	found: list[tuple[str, int, str]] = []
	seen: set[tuple[int, str]] = set()

	def add(offset: int, kind: str) -> None:
		item = (_line(text, offset), kind)
		if item in seen:
			return
		seen.add(item)
		found.append((relative, item[0], item[1]))

	for match in EMAIL_RE.finditer(text):
		if not _is_placeholder_email(match.group(1)):
			add(match.start(1), 'email')
	for match in PASSWORD_RE.finditer(text):
		if not _is_placeholder_secret(match.group(1)):
			add(match.start(1), 'password')

	tree = ast.parse(text)
	for node in ast.walk(tree):
		value_node = None
		name = ''
		if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
			name = node.targets[0].id
			value_node = node.value
		elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
			name = node.target.id
			value_node = node.value
		elif isinstance(node, ast.keyword) and node.arg:
			name = node.arg
			value_node = node.value
		elif isinstance(node, ast.Dict):
			for key, value in zip(node.keys, node.values):
				if isinstance(key, ast.Constant) and isinstance(key.value, str) and SECRET_NAME_RE.search(key.value):
					if isinstance(value, ast.Constant) and isinstance(value.value, str) and not _is_placeholder_secret(value.value):
						found.append((relative, value.lineno, 'password'))
			continue
		if value_node is None or not SECRET_NAME_RE.search(name):
			continue
		if isinstance(value_node, ast.Constant) and isinstance(value_node.value, str) and not _is_placeholder_secret(value_node.value):
			found.append((relative, value_node.lineno, 'password'))
	return found


def _static_text(node: ast.AST | None, bindings: dict[str, str]) -> str:
	"""Concatenate literal pieces of a task expression.

	Environment lookups and other calls contribute nothing, so a task that
	reads credentials from the environment does not keep those values here.
	A name bound to a string literal is included, so moving the same literal
	into a variable still counts.
	"""
	if node is None:
		return ''
	if isinstance(node, ast.Constant) and isinstance(node.value, str):
		return node.value
	if isinstance(node, ast.JoinedStr):
		parts: list[str] = []
		for part in node.values:
			if isinstance(part, ast.Constant) and isinstance(part.value, str):
				parts.append(part.value)
			elif isinstance(part, ast.FormattedValue):
				parts.append(_static_text(part.value, bindings) if _is_literal_name(part.value, bindings) else '')
		return ''.join(parts)
	if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add,)):
		return _static_text(node.left, bindings) + _static_text(node.right, bindings)
	if isinstance(node, ast.Name) and node.id in bindings:
		return bindings[node.id]
	return ''


def _is_literal_name(node: ast.AST, bindings: dict[str, str]) -> bool:
	return isinstance(node, ast.Name) and node.id in bindings


def example_agent_task(path: Path) -> tuple[str, dict[str, str] | None]:
	"""Resolve the task string and static sensitive_data map passed to Agent.

	This reads the example the way the module binds those values. It does not
	execute the module, so it does not start a browser or sign in anywhere.
	"""
	tree = ast.parse(path.read_text(encoding='utf-8'))
	string_bindings: dict[str, str] = {}
	for node in tree.body:
		if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
			continue
		string_bindings[node.targets[0].id] = _static_text(node.value, string_bindings)

	agent_call = None
	for node in ast.walk(tree):
		if not isinstance(node, ast.Call):
			continue
		func = node.func
		name = func.id if isinstance(func, ast.Name) else getattr(func, 'attr', '')
		if name == 'Agent':
			agent_call = node
			break
	if agent_call is None:
		raise AssertionError(f'{path} does not construct an Agent')

	task = None
	sensitive: dict[str, str] | None = None
	for keyword in agent_call.keywords:
		if keyword.arg == 'task':
			task = _static_text(keyword.value, string_bindings)
		elif keyword.arg == 'sensitive_data' and isinstance(keyword.value, ast.Dict):
			resolved: dict[str, str] = {}
			static = True
			for key, value in zip(keyword.value.keys, keyword.value.values):
				if (
					isinstance(key, ast.Constant)
					and isinstance(key.value, str)
					and isinstance(value, ast.Constant)
					and isinstance(value.value, str)
				):
					resolved[key.value] = value.value
				else:
					static = False
					break
			if static:
				sensitive = resolved
	if task is None:
		raise AssertionError(f'{path} does not pass a static task string to Agent')
	return task, sensitive


def _prompt_for_task(task: str, sensitive_data: dict[str, str] | None) -> str:
	"""Build the same initial prompt Agent.__init__ asks MessageManager to build."""
	manager = MessageManager(
		llm=object(),  # type: ignore[arg-type]
		task=task,
		action_descriptions='',
		system_prompt_class=SystemPrompt,
		sensitive_data=sensitive_data,
	)
	for message in manager.get_messages():
		content = message.content
		if isinstance(message, HumanMessage) and isinstance(content, str) and content.startswith('Your ultimate task is:'):
			return content
	return ''


def test_public_examples_do_not_embed_account_credentials():
	leaks: list[tuple[str, int, str]] = []
	for path in sorted(EXAMPLES.rglob('*.py')):
		leaks.extend(source_leaks(path))
	rendered = ', '.join(f'{path}:{line} ({kind})' for path, line, kind in leaks)
	assert leaks == [], f'hardcoded account email or password in example source: {rendered}'


def test_shopping_agent_prompt_does_not_receive_account_credentials():
	task, sensitive_data = example_agent_task(SHOPPING)
	prompt = _prompt_for_task(task, sensitive_data)
	assert prompt.startswith('Your ultimate task is:'), 'MessageManager did not embed the shopping task'
	if 'Migros' in task:
		assert 'Migros' in prompt
	leaks = source_leaks_in_text(prompt)
	rendered = ', '.join(f'prompt:{line} ({kind})' for line, kind in leaks)
	assert leaks == [], f'shopping task embedded account credentials in the agent prompt: {rendered}'


def source_leaks_in_text(text: str) -> list[tuple[int, str]]:
	found: list[tuple[int, str]] = []
	seen: set[tuple[int, str]] = set()
	for match in EMAIL_RE.finditer(text):
		if _is_placeholder_email(match.group(1)):
			continue
		item = (_line(text, match.start(1)), 'email')
		if item not in seen:
			seen.add(item)
			found.append(item)
	for match in PASSWORD_RE.finditer(text):
		if _is_placeholder_secret(match.group(1)):
			continue
		item = (_line(text, match.start(1)), 'password')
		if item not in seen:
			seen.add(item)
			found.append(item)
	return found
