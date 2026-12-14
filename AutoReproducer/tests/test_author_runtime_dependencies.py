"""Missing imports trigger bounded retries; unrelated failures remain truthful."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from src.author_runtime_dependencies import MAX_DEPENDENCY_REPAIRS, repair_requirement, run_with_dependency_repair
from src.discovered_repository_plan import _author_imports, _citations, _requirements, build_evidence_packet
from src.discovered_repository_reproduction import environment_for_plan
from src.dependency_versions import compatibility_pins
from discovered_fixtures import make_experiment


def plan():
    return {'scope': 'author_code_execution', 'capture': {'device': 'cpu'},
            'requirements': {'author': ['einops==0.8.0'], 'repository_namespaces': []}}


@pytest.mark.parametrize('error', [
    'ValueError: invalid dataset', 'ImportError: cannot import name removed from numpy',
    "ModuleNotFoundError: No module named 'author_model'", "ModuleNotFoundError: No module named 'os'",
])
def test_non_missing_dependency_and_original_local_modules_are_not_pypi_repairs(error):
    assert repair_requirement(error, plan(), {'file_inventory': {'author_model.py': {}}}) is None


def test_readme_pin_is_preferred_and_native_package_aliases_keep_matching_pair():
    packet = {'file_inventory': {}}
    assert repair_requirement("ModuleNotFoundError: No module named 'einops'", plan(), packet)['requirement'] == 'einops==0.8.0'
    fix = repair_requirement("ModuleNotFoundError: No module named 'torchvision'", plan(), packet)
    assert fix['requirement'] == 'torchvision==' + compatibility_pins()['torchvision']


def cli_missing_import(module='yaml', distribution='PyYAML'):
    return ("usage: train.py [-h] [--config CONFIG]\n"
            f"train.py: error: Could not import {module}. "
            f"It can be installed by running 'pip install {distribution}'\n")


@pytest.mark.parametrize('module,distribution,expected', [
    ('yaml', 'PyYAML', 'pyyaml==' + compatibility_pins()['pyyaml']),
    ('cv2', 'opencv-python', 'opencv-python'),
    ('external_engine', 'External-Engine', 'external-engine'),
])
def test_terminal_cli_missing_import_uses_existing_distribution_identity(module, distribution, expected):
    fix = repair_requirement(cli_missing_import(module, distribution), plan(), {'file_inventory': {}})
    assert fix['module'] == module
    assert fix['requirement'] == expected
    assert fix['source'] == 'actual_cli_missing_module_error'


@pytest.mark.parametrize('diagnostic', [
    cli_missing_import(distribution='unrelated-package'),
    cli_missing_import(distribution='PyYAML --extra-index-url https://example.invalid'),
    cli_missing_import(distribution='PyYAML==9.9'),
    cli_missing_import(distribution='https://example.invalid/dependency.whl'),
    cli_missing_import().replace("'pip install PyYAML'", "'pip install PyYAML; echo done'"),
    cli_missing_import().replace("'pip install PyYAML'", "'pip install PyYAML\""),
    cli_missing_import() + 'ValueError: invalid dataset\n',
    cli_missing_import() + 'Continuing without optional config loader\n',
    'Example: "' + cli_missing_import().strip() + '"\n',
    "ModuleNotFoundError: No module named 'einops'\ntrain.py: error: invalid dataset\n",
])
def test_cli_install_advice_must_be_complete_terminal_and_consistent(diagnostic):
    assert repair_requirement(diagnostic, plan(), {'file_inventory': {}}) is None


def test_terminal_cli_import_takes_precedence_over_an_earlier_caught_import_error():
    diagnostic = "ModuleNotFoundError: No module named 'einops'\n" + cli_missing_import()
    assert repair_requirement(diagnostic, plan(), {'file_inventory': {}})['module'] == 'yaml'


@pytest.mark.parametrize('module,distribution,requirements,inventory', [
    ('os', 'os', [], {}),
    ('author_model', 'author-model', [], {'lib/author_model.py': {}}),
    ('yaml', 'PyYAML', ['PyYAML==5.4.1', 'PyYAML==6.0.2'], {}),
    ('yaml', 'PyYAML', ['PyYAML @ https://example.invalid/dependency.whl'], {}),
])
def test_cli_import_retains_stdlib_repository_and_declaration_guards(
        module, distribution, requirements, inventory):
    current_plan = plan()
    current_plan['requirements']['author'] = requirements
    assert repair_requirement(cli_missing_import(module, distribution), current_plan,
                              {'file_inventory': inventory}) is None


def test_cli_import_retains_an_unambiguous_author_requirement():
    current_plan = plan()
    current_plan['requirements']['author'] = ['external-engine==2.4']
    fix = repair_requirement(cli_missing_import('external_engine', 'External-Engine'), current_plan,
                             {'file_inventory': {}})
    assert fix['requirement'] == 'external-engine==2.4'


def test_unknown_imports_use_author_declarations_or_wait_for_actual_error(tmp_path):
    fixture = make_experiment(tmp_path)
    path = fixture['workspace'] / 'train.py'
    text = 'import einops\nimport missing_dependency\n' + path.read_text('utf8')
    path.write_text(text, encoding='utf8')
    import hashlib
    fixture['snapshot']['files']['train.py'] = hashlib.sha256(path.read_bytes()).hexdigest()
    next(x for x in fixture['proposal']['citations'] if x['id'] == 'script')['quote'] = text
    deps = fixture['workspace'] / 'requirements.txt'
    deps.write_text('torch==1.13.1\neinops==0.8.0\n', encoding='utf8')
    fixture['snapshot']['files']['requirements.txt'] = hashlib.sha256(deps.read_bytes()).hexdigest()
    next(x for x in fixture['proposal']['citations'] if x['id'] == 'requirements')['quote'] = deps.read_text('utf8')
    fixture['proposal']['requirements']['author'].append('einops==0.8.0')
    packet = build_evidence_packet(fixture['pdf'], fixture['workspace'], fixture['snapshot'])
    packet['author_execution_only'] = True
    citations = _citations(fixture['proposal'], packet, fixture['workspace'])
    compiled = _requirements(fixture['proposal']['requirements'], citations, packet, step=fixture['proposal']['steps'][0])
    assert compiled['declared_runtime_pins'] == ['einops==0.8.0']
    assert compiled['deferred_runtime_imports'][0]['module'] == 'missing_dependency'
    environment = environment_for_plan({**plan(), 'requirements': compiled})
    assert 'einops==0.8.0' in environment['requirements_txt']
    assert 'einops' in environment['dependency_health_imports']
    packet['author_execution_only'] = False
    with pytest.raises(ValueError, match='outside the reviewed runtime'):
        _requirements(fixture['proposal']['requirements'], citations, packet, step=fixture['proposal']['steps'][0])


class FailingRunner:
    def __init__(self, errors):
        self.errors, self.calls = iter(errors), []

    def run(self, workspace, steps, env_config, on_event):
        self.calls.append((deepcopy(steps), deepcopy(env_config)))
        error = next(self.errors)
        on_event({'type': 'execution_run', 'execution_id': str(len(self.calls)), 'status': 'error' if error else 'success'})
        return {'success': not error, 'run_dir': '/retained/' + str(len(self.calls)), 'final': {'stderr': error}}


@pytest.mark.parametrize('health_check', [True, False])
def test_two_missing_modules_install_and_retry_same_author_argv_without_ending_task(tmp_path, health_check):
    runner = FailingRunner(["ModuleNotFoundError: No module named 'einops'",
                            "ModuleNotFoundError: No module named 'yaml'", ''])
    steps = [{'argv': ['python', 'train.py', '--epochs', '200'], 'timeout_s': None}]
    frozen_requirement = 'torch==' + compatibility_pins()['torch'] + '\n'
    environment = {'requirements_txt': frozen_requirement, 'auto_prepare': False, 'require_prepared': True,
                   'dependency_health_check': health_check,
                   'deadline_monotonic': 0}
    data, events, validations = {}, [], []
    result = run_with_dependency_repair(runner, tmp_path, steps, environment, plan(), {'file_inventory': {}},
                                       tmp_path, data, events.append, lambda: validations.append(True))
    assert result['success'] is True and len(runner.calls) == 3
    assert all(call[0] == steps for call in runner.calls)
    assert all(call[1].get('deadline_monotonic') is None for call in runner.calls)
    assert 'einops==0.8.0' in runner.calls[1][1]['requirements_txt']
    assert 'pyyaml==6.0.2' in runner.calls[2][1]['requirements_txt']
    assert runner.calls[2][1].get('dependency_health_imports') == (['einops', 'yaml'] if health_check else None)
    assert runner.calls[1][1]['auto_prepare'] is True and runner.calls[1][1]['require_prepared'] is False
    assert len(data['dependency_repair_attempts']) == 2 and len(validations) == 3
    assert 'einops==0.8.0' in result['effective_env_config']['requirements_txt']
    assert 'pyyaml==6.0.2' in result['effective_env_config']['requirements_txt']
    assert environment['requirements_txt'] == frozen_requirement


def test_real_argument_parser_failure_retries_the_original_command_after_a_missing_import(tmp_path):
    # Generate actual parser stderr and exit status, including its usage line;
    # the dependency retry must handle this without rewriting the author argv.
    script = ("import argparse\nargparse.ArgumentParser(prog='train.py').error("
              '"Could not import yaml. It can be installed by running \'pip install PyYAML\'")')
    process = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=False)
    assert process.returncode == 2 and process.stderr.startswith('usage: train.py')
    runner = FailingRunner(["ModuleNotFoundError: No module named 'configargparse'", process.stderr, ''])
    steps = [{'argv': ['python', 'train.py', '--config', 'author.yml', '--epochs', '200'], 'timeout_s': None}]
    data = {}
    analyze = Mock(return_value=None)
    result = run_with_dependency_repair(runner, tmp_path, steps, {}, plan(), {'file_inventory': {}},
                                       tmp_path, data, lambda e: None, lambda: None, analyze_failure=analyze)
    assert result['success'] and len(runner.calls) == 3
    assert all(call[0] == steps for call in runner.calls)
    assert 'configargparse' in runner.calls[1][1]['requirements_txt'].splitlines()
    assert 'pyyaml==' + compatibility_pins()['pyyaml'] in runner.calls[2][1]['requirements_txt'].splitlines()
    assert [item['module'] for item in data['dependency_repair_attempts']] == ['configargparse', 'yaml']
    assert data['dependency_repair_attempts'][1]['source'] == 'actual_cli_missing_module_error'
    analyze.assert_not_called()


def test_repeated_missing_module_does_not_retry_forever_or_report_success(tmp_path):
    runner = FailingRunner(["ModuleNotFoundError: No module named 'einops'"] * 2)
    result = run_with_dependency_repair(runner, tmp_path, [], {}, plan(), {'file_inventory': {}},
                                       tmp_path, {}, lambda e: None, lambda: None)
    assert result['success'] is False and len(runner.calls) == 2


def test_installation_deadline_does_not_trigger_model_or_missing_import_repair(tmp_path):
    runner = FailingRunner(["Earlier output: ModuleNotFoundError: No module named 'einops'\n"
                            "Installer exceeded total time limit"])
    analyze = Mock(return_value={'action': 'replace_compatibility_pin',
                                 'previous': 'numpy==1.26.4', 'requirement': 'numpy==1.24.4'})
    environment = {'requirements_txt': 'numpy==1.26.4', 'dependency_failure_kind': 'installation_timeout'}
    data = {}
    result = run_with_dependency_repair(runner, tmp_path, [], environment, plan(), {'file_inventory': {}},
                                       tmp_path, data, lambda e: None, lambda: None, analyze_failure=analyze)
    assert result['success'] is False and len(runner.calls) == 1
    assert result['effective_env_config']['requirements_txt'] == 'numpy==1.26.4'
    assert not data['dependency_repair_attempts'] and not data['model_dependency_repairs']
    analyze.assert_not_called()


def test_repair_budget_is_shared_by_preflight_and_training(tmp_path):
    data = {'dependency_repair_attempts': [{'package': str(i)} for i in range(MAX_DEPENDENCY_REPAIRS)]}
    runner = FailingRunner(["ModuleNotFoundError: No module named 'einops'"])
    result = run_with_dependency_repair(runner, tmp_path, [], {}, plan(), {'file_inventory': {}},
                                       tmp_path, data, lambda e: None, lambda: None)
    assert result['success'] is False and len(runner.calls) == 1
    assert len(data['dependency_repair_attempts']) == MAX_DEPENDENCY_REPAIRS


def test_pyg_retries_share_the_same_eight_error_budget(tmp_path):
    data = {'pyg_repair_attempts': [{} for _ in range(MAX_DEPENDENCY_REPAIRS)]}
    runner = FailingRunner(['RuntimeError: older version of PyG'])
    repair = Mock(return_value={'kind': 'pyg_legacy_data_state'})
    result = run_with_dependency_repair(runner, tmp_path, [], {}, plan(), {'file_inventory': {}},
        tmp_path, data, lambda event: None, lambda: None, repair_pyg=repair)
    assert not result['success'] and len(runner.calls) == 1
    repair.assert_not_called()


def test_pyg_repair_retries_unchanged_author_command_and_keeps_failure(tmp_path):
    runner = FailingRunner(['RuntimeError: older version of PyG', ''])
    steps = [{'argv': ['python', 'train.py', '--epochs', '1000'], 'timeout_s': None}]
    repair = Mock(return_value={'kind': 'pyg_legacy_data_state'})
    data = {}
    result = run_with_dependency_repair(runner, tmp_path, steps, {}, plan(), {'file_inventory': {}},
        tmp_path, data, lambda event: None, lambda: None, repair_pyg=repair)
    assert result['success'] and len(runner.calls) == 2
    assert all(call[0] == steps for call in runner.calls)
    assert len(data['pyg_repair_attempts']) == 1
    assert data['pyg_repair_attempts'][0]['failed_execution_dir'] == '/retained/1'


def test_more_than_three_distinct_missing_modules_can_be_repaired(tmp_path):
    modules = ['einops', 'yaml', 'tqdm', 'pandas', 'seaborn']
    runner = FailingRunner(["ModuleNotFoundError: No module named '" + module + "'" for module in modules] + [''])
    result = run_with_dependency_repair(runner, tmp_path, [], {}, plan(), {'file_inventory': {}},
                                       tmp_path, {}, lambda e: None, lambda: None)
    assert result['success'] is True and len(runner.calls) == 6


@pytest.mark.parametrize('diagnostic', [
    "Log excerpt: train.py: error: Could not import yaml. It can be installed by running 'pip install PyYAML'\n",
    "usage: Log excerpt: train.py [-h]\nLog excerpt: train.py: error: Could not import yaml. It can be installed by running 'pip install PyYAML'\n",
    cli_missing_import().replace('train.py: error:', '\"train.py: error:'),
    cli_missing_import().replace('train.py: error:', '[INFO] train.py: error:'),
    cli_missing_import().split('\n', 1)[1],
    cli_missing_import().replace('usage: train.py', 'usage: other.py'),
    cli_missing_import().replace('usage: train.py', 'usage: train.py-other'),
    cli_missing_import().replace('train.py: error:', 'other.py: error:'),
    cli_missing_import().replace('yaml.', 'yaml.removed_api.'),
    "usage: train.py [-h]\nusage: other.py [-h]\n" + cli_missing_import().split('\n', 1)[1],
])
def test_cli_repair_requires_matching_last_usage_and_root_import(diagnostic):
    assert repair_requirement(diagnostic, plan(), {'file_inventory': {}}) is None


@pytest.mark.parametrize('program', ['train.py', 'python -m train', r'C:\author repo\train.py', '中文目录/train.py'])
@pytest.mark.parametrize('newline', ['\n', '\r\n'])
def test_matching_literal_program_preserves_supported_paths(program, newline):
    diagnostic = cli_missing_import().replace('train.py', program).replace('\n', newline)
    assert repair_requirement(diagnostic, plan(), {'file_inventory': {}})['requirement'] == 'pyyaml==6.0.2'


def test_cli_namespace_is_kept_local_with_matching_usage():
    current_plan = plan()
    current_plan['requirements']['repository_namespaces'] = [{'name': 'author_engine'}]
    assert repair_requirement(cli_missing_import('author_engine', 'author-engine'), current_plan,
                              {'file_inventory': {}}) is None
