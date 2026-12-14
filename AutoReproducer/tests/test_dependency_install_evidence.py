"""Offline contracts for sanitized, bounded pip build evidence."""
import hashlib
from pathlib import Path

import pytest

import src.dependency_install_evidence as evidence
from src.agents.code_executor import _safe_install_diagnostic


INSTALLATION_ID = 'a' * 32


def archive(tmp_path, text=None, **kwargs):
    work = tmp_path / 'scratch'
    work.mkdir(exist_ok=True)
    if text is not None:
        (work / 'pip-progress.log').write_bytes(text.encode('utf-8'))
    return evidence.archive_install_log(work, tmp_path / 'retained', INSTALLATION_ID,
                                        'error', redact=_safe_install_diagnostic, **kwargs)


@pytest.mark.parametrize('newline', ['\n', '\r\n'])
def test_complete_log_preserves_early_build_traceback_and_matches_sanitized_hash(tmp_path, newline):
    text = ('Collecting broken-package==1.2.3\nTraceback: EARLY_BUILD_FAILURE\n'
            + 'generic pip tail\n' * 500 + 'last line\n').replace('\n', newline)
    receipt = archive(tmp_path, text)
    stored = Path(receipt['path']).read_bytes()
    assert stored == text.encode('utf-8')
    assert receipt['status'] == 'retained' and receipt['complete'] and not receipt['truncated']
    assert not receipt['incomplete_source'] and receipt['sanitized_bytes_complete']
    assert receipt['source_bytes'] == receipt['source_read_bytes'] == len(stored)
    assert receipt['stored_bytes'] == receipt['sanitized_bytes'] == len(stored)
    assert receipt['sha256'] == hashlib.sha256(stored).hexdigest()
    assert Path(receipt['relative_path']).parts == Path(receipt['path']).relative_to(tmp_path / 'retained').parts


def test_credentials_are_removed_from_http_vcs_file_and_authorization_evidence(tmp_path):
    text = ('index https://user:passwordsecret@packages.invalid/pathsecret/simple?token=querysecret\n'
            'package @ git+https://vcsuser:vcspassword@github.com/pathcredential/repo?key=gitquery\n'
            'package @ git+ssh://sshuser:sshpassword@git.invalid/sshpathsecret\n'
            'package @ file:///local/pathfilesecret\n'
            'git clone scpuser@git.invalid:scppathsecret/repo.git\n'
            'Authorization: Bearer headersecret\nAuthorization: Basic basicsecret\n'
            '"Authorization": "Bearer jsonheadersecret"\n'
            "API_KEY='quoted credentialsecret'\nTOKEN=tokensecret\n"
            'Bearer standalonesecret\nsk-fictionalsecret12345678\n')
    receipt = archive(tmp_path, text)
    stored = Path(receipt['path']).read_text('utf-8')
    persisted = stored + repr(receipt)
    for secret in ('passwordsecret', 'pathsecret', 'querysecret', 'vcsuser', 'vcspassword',
                   'pathcredential', 'gitquery', 'sshuser', 'sshpassword', 'sshpathsecret',
                   'pathfilesecret', 'scpuser', 'scppathsecret', 'headersecret', 'basicsecret',
                   'jsonheadersecret', 'credentialsecret', 'tokensecret', 'standalonesecret',
                   'fictionalsecret12345678'):
        assert secret not in persisted
    assert 'packages.invalid' in stored and 'github.com' in stored
    assert receipt['sha256'] == hashlib.sha256(stored.encode('utf-8')).hexdigest()


def test_output_limit_preserves_sanitized_head_and_tail_and_marks_omission(tmp_path):
    text = 'EARLY_PACKAGE_BUILD_ERROR\n' + '汉字 middle\n' * 500 + 'FINAL_PIP_ERROR\n'
    receipt = archive(tmp_path, text, max_bytes=400)
    stored = Path(receipt['path']).read_bytes()
    decoded = stored.decode('utf-8')
    assert 'EARLY_PACKAGE_BUILD_ERROR' in decoded and 'FINAL_PIP_ERROR' in decoded
    assert 'middle omitted' in decoded
    assert receipt['truncated'] and not receipt['complete'] and not receipt['incomplete_source']
    assert receipt['source_bytes'] > receipt['stored_bytes'] <= 400
    assert receipt['stored_bytes'] == len(stored)
    assert receipt['sha256'] == hashlib.sha256(stored).hexdigest()


def test_source_read_limit_drops_partial_credential_lines_and_never_claims_full_size(tmp_path):
    # Both cut positions fall inside one long credential-bearing line.
    text = ('EARLY_BUILD_FAILURE\nAuthorization: Bearer ' + 'boundarysecret' * 500
            + '\nFINAL_PIP_ERROR\n')
    receipt = archive(tmp_path, text, max_bytes=500, max_source_bytes=256)
    stored = Path(receipt['path']).read_text('utf-8')
    assert 'boundarysecret' not in stored and 'EARLY_BUILD_FAILURE' in stored and 'FINAL_PIP_ERROR' in stored
    assert 'read limit' in stored
    assert receipt['incomplete_source'] and receipt['truncated'] and not receipt['complete']
    assert not receipt['sanitized_bytes_complete'] and receipt['source_read_bytes'] <= 256
    assert receipt['source_bytes'] == len(text.encode('utf-8'))


def test_missing_and_unreadable_source_are_safe_evidence_failures(monkeypatch, tmp_path):
    receipt = archive(tmp_path)
    assert receipt['status'] == 'missing' and receipt['reason'] == 'source_missing'
    assert not (tmp_path / 'retained').exists()
    (tmp_path / 'scratch' / 'pip-progress.log').write_text('source', encoding='utf-8')
    monkeypatch.setattr(evidence.os, 'open', lambda *args, **kwargs: (_ for _ in ()).throw(
        PermissionError('private credential in exception must not persist')))
    receipt = archive(tmp_path)
    assert receipt['reason'] == 'source_unreadable'
    assert 'credential' not in repr(receipt) and not (tmp_path / 'retained').exists()


@pytest.mark.parametrize('linked', ['log', 'source_root', 'destination'])
def test_linked_sources_and_destinations_are_rejected(tmp_path, require_symlinks, linked):
    work = tmp_path / 'scratch'
    work.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'pip-progress.log').write_text('outside-secret', encoding='utf-8')
    if linked == 'log':
        (work / 'pip-progress.log').symlink_to(outside / 'pip-progress.log')
    elif linked == 'source_root':
        work.rmdir()
        work.symlink_to(outside, target_is_directory=True)
    else:
        (work / 'pip-progress.log').write_text('inside', encoding='utf-8')
        (tmp_path / 'retained').symlink_to(outside, target_is_directory=True)
    receipt = archive(tmp_path)
    assert receipt['status'] == 'failed' and receipt['reason'].startswith('unsafe_')
    assert 'outside-secret' not in repr(receipt)
    assert sorted(item.name for item in outside.iterdir()) == ['pip-progress.log']


def test_junction_check_rejects_a_linked_ancestor(monkeypatch, tmp_path):
    work = tmp_path / 'scratch'
    work.mkdir()
    (work / 'pip-progress.log').write_text('must not be read', encoding='utf-8')
    monkeypatch.setattr(evidence, 'is_link', lambda path: path == tmp_path)
    receipt = archive(tmp_path)
    assert receipt['reason'] == 'unsafe_source_path' and not (tmp_path / 'retained').exists()


def test_destination_failure_and_atomic_write_failure_never_keep_staging_bytes(monkeypatch, tmp_path):
    retained = tmp_path / 'retained'
    retained.write_text('existing file', encoding='utf-8')
    receipt = archive(tmp_path, 'Authorization: Bearer originalsecret\n')
    assert receipt['status'] == 'failed' and receipt['reason'] == 'destination_unavailable'
    assert retained.read_text('utf-8') == 'existing file'
    retained.unlink()
    monkeypatch.setattr(evidence.os, 'replace', lambda *args: (_ for _ in ()).throw(OSError('private URL')))
    receipt = archive(tmp_path)
    assert receipt['status'] == 'failed' and 'private URL' not in repr(receipt)
    assert not list(retained.rglob('*.log')) and not list(retained.rglob('*.tmp'))


def test_reused_installation_ids_cannot_overwrite_earlier_logs(tmp_path):
    first = archive(tmp_path, 'first build\n')
    second = archive(tmp_path, 'second build\n')
    assert first['path'] != second['path']
    assert Path(first['path']).read_text('utf-8') == 'first build\n'
    assert Path(second['path']).read_text('utf-8') == 'second build\n'
