"""Credential redaction preserves JSON and complete quoted values."""
import json

import pytest

from src.agents.code_executor import _safe_install_diagnostic


@pytest.mark.parametrize('credential', [
    'double"quote\\backslash\nnewline', "single'quote\\backslash",
    'Bearer quoted-authorization', 'Basic quoted-authorization',
])
def test_pip_json_credentials_preserve_nested_structure_and_escaped_quotes(credential):
    text = json.dumps([{'password': credential, 'nested': {'OPENAI_API_KEY': credential}},
                       {'normal': [1, True, None]}])
    safe = _safe_install_diagnostic(text)
    assert json.loads(safe) == [{'password': '[REDACTED]',
                                'nested': {'OPENAI_API_KEY': '[REDACTED]'}},
                               {'normal': [1, True, None]}]
    assert 'quoted-authorization' not in safe and 'backslash' not in safe


@pytest.mark.parametrize('source, expected', [
    (r"PASSWORD='single\'quote\\path private-value'", "PASSWORD='[REDACTED]'"),
    (r'API_KEY="double\"quote\\path private-value"', 'API_KEY="[REDACTED]"'),
    ('Authorization: "Bearer quoted-value"', 'Authorization: "[REDACTED]"'),
    ("Authorization: 'Basic quoted-value'", "Authorization: '[REDACTED]'"),
])
def test_pip_quoted_assignments_keep_delimiters_and_remove_whole_credential(source, expected):
    assert _safe_install_diagnostic(source) == expected


def test_pip_json_scalar_credentials_remain_valid_json():
    text = json.dumps({'password': 123456, 'token': False, 'access_token': None,
                       'normal': [1, True, None]})
    assert json.loads(_safe_install_diagnostic(text)) == {
        'password': '[REDACTED]', 'token': '[REDACTED]', 'access_token': '[REDACTED]',
        'normal': [1, True, None]}


def test_pip_key_redaction_uses_shared_evidence_marker():
    assert _safe_install_diagnostic('sk-' + 'x' * 24) == '[REDACTED]'


@pytest.mark.parametrize('authorization', [
    'Bearer "quoted fictional credential"', "Basic 'quoted fictional credential'",
    r'Bearer "quoted \"fictional\" credential\\path"',
    r"Basic 'quoted \'fictional\' credential\\path'",
])
@pytest.mark.parametrize('prefix, expected', [
    ('Authorization: ', 'Authorization: [REDACTED]'),
    ('', '[REDACTED authorization]'),
])
def test_pip_authorization_consumes_complete_quoted_token(authorization, prefix, expected):
    assert _safe_install_diagnostic(prefix + authorization) == expected
