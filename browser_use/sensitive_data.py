"""Helpers for `sensitive_data`.

Secrets are bound to domains with the format `{domain: {placeholder: value}}`.
A placeholder is only replaced when the document that receives the value has a
hostname equal to that domain or a subdomain of it. Entries in the older flat
format `{placeholder: value}` are not bound to any domain and are never
substituted.
"""

import re
from typing import Any, Dict, Optional
from urllib.parse import urlparse

SECRET_PATTERN = re.compile(r'<secret>(.*?)</secret>')

SensitiveData = Dict[str, Any]


def _normalize_host(value: str) -> Optional[str]:
	value = value.strip()
	if not value:
		return None
	parsed = urlparse(value if '//' in value else f'//{value}')
	host = parsed.hostname
	if not host:
		return None
	return host.rstrip('.') or None


def has_unbound_secrets(sensitive_data: Optional[SensitiveData]) -> bool:
	return bool(sensitive_data) and any(not isinstance(v, dict) for v in sensitive_data.values())


def all_secrets(sensitive_data: Optional[SensitiveData]) -> Dict[str, str]:
	"""Every placeholder and value, bound or not. Use only to redact values, never to substitute them."""
	result: Dict[str, str] = {}
	for key, value in (sensitive_data or {}).items():
		if isinstance(value, dict):
			for placeholder, secret in value.items():
				if isinstance(secret, str):
					result[placeholder] = secret
		elif isinstance(value, str):
			result[key] = value
	return result


def secrets_for_url(sensitive_data: Optional[SensitiveData], url: Optional[str]) -> Dict[str, str]:
	"""Secrets that may be sent to a document at `url`."""
	if not sensitive_data or not url:
		return {}
	parsed = urlparse(url)
	if parsed.scheme not in ('http', 'https') or not parsed.hostname:
		return {}
	host = parsed.hostname.rstrip('.')

	matches: list[tuple[str, Dict[str, Any]]] = []
	for domain, secrets in sensitive_data.items():
		if not isinstance(secrets, dict):
			continue
		bound = _normalize_host(domain)
		if bound and (host == bound or host.endswith('.' + bound)):
			matches.append((bound, secrets))

	result: Dict[str, str] = {}
	# More specific domains win over their parents.
	for _, secrets in sorted(matches, key=lambda m: len(m[0])):
		result.update({k: v for k, v in secrets.items() if isinstance(v, str)})
	return result


def replace_secrets(value: Any, secrets: Dict[str, str]) -> Any:
	if not secrets:
		return value
	if isinstance(value, str):
		for placeholder in SECRET_PATTERN.findall(value):
			if placeholder in secrets:
				value = value.replace(f'<secret>{placeholder}</secret>', secrets[placeholder])
		return value
	if isinstance(value, dict):
		return {k: replace_secrets(v, secrets) for k, v in value.items()}
	if isinstance(value, list):
		return [replace_secrets(v, secrets) for v in value]
	return value
