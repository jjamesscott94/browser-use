import logging
import re
import time
from functools import wraps
from typing import Any, Callable, Coroutine, Dict, Optional, ParamSpec, TypeVar

logger = logging.getLogger(__name__)


# Define generic type variables for return type and parameters
R = TypeVar('R')
P = ParamSpec('P')


def time_execution_sync(additional_text: str = '') -> Callable[[Callable[P, R]], Callable[P, R]]:
	def decorator(func: Callable[P, R]) -> Callable[P, R]:
		@wraps(func)
		def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
			start_time = time.time()
			result = func(*args, **kwargs)
			execution_time = time.time() - start_time
			logger.debug(f'{additional_text} Execution time: {execution_time:.2f} seconds')
			return result

		return wrapper

	return decorator


def time_execution_async(
	additional_text: str = '',
) -> Callable[[Callable[P, Coroutine[Any, Any, R]]], Callable[P, Coroutine[Any, Any, R]]]:
	def decorator(func: Callable[P, Coroutine[Any, Any, R]]) -> Callable[P, Coroutine[Any, Any, R]]:
		@wraps(func)
		async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
			start_time = time.time()
			result = await func(*args, **kwargs)
			execution_time = time.time() - start_time
			logger.debug(f'{additional_text} Execution time: {execution_time:.2f} seconds')
			return result

		return wrapper

	return decorator


def redact_sensitive_data(text: str, sensitive_data: Optional[Dict[str, str]]) -> str:
	"""Replace configured sensitive values in text with their <secret>key</secret> placeholder.

	Besides exact matches, this also catches copies where whitespace, punctuation or
	escape characters were inserted between the characters of a value (for example
	markdown escaping, or a value restated with spaces between its characters).
	"""
	if not text or not sensitive_data:
		return text

	entries = sorted(((key, val) for key, val in sensitive_data.items() if val), key=lambda kv: len(kv[1]), reverse=True)
	if not entries:
		return text

	separator = r'[\W_]*'
	group_keys: list[str] = []
	alternatives: list[str] = []
	for key, val in entries:
		group_keys.append(key)
		alternatives.append('(' + separator.join(re.escape(char) for char in val) + ')')
	pattern = re.compile('|'.join(alternatives))

	def replace(match: re.Match) -> str:
		return f'<secret>{group_keys[match.lastindex - 1]}</secret>'  # type: ignore[operator]

	return pattern.sub(replace, text)


def singleton(cls):
	instance = [None]

	def wrapper(*args, **kwargs):
		if instance[0] is None:
			instance[0] = cls(*args, **kwargs)
		return instance[0]

	return wrapper
