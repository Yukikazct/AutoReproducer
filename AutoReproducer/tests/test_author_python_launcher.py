"""Literal wrapper analysis never imports or executes invented author sources."""
import pytest

from src.author_python_launcher import single_python_launcher


INVENTORY = {'src/train.py', 'src/package/train.py'}


@pytest.mark.parametrize('source,expected', [
    ("import os\nos.system('python train.py --epochs 400 --seed 1')",
     ['python', 'train.py', '--epochs', '400', '--seed', '1']),
    ("import os as process\nprocess.system('python3 -u train.py --epochs 400')",
     ['python3', '-u', 'train.py', '--epochs', '400']),
    ("from subprocess import run as launch\nlaunch(['python', 'train.py', '--epochs', '400'], check=True)",
     ['python', 'train.py', '--epochs', '400']),
    ("import sys, subprocess\nsubprocess.Popen([sys.executable, 'train.py', '--epochs', '400'])",
     ['python', 'train.py', '--epochs', '400']),
    ("import subprocess\nsubprocess.call(['python', '-m', 'package.train', '--epochs', '400'])",
     ['python', '-m', 'package.train', '--epochs', '400']),
])
def test_exact_single_python_child_is_source_evidence(source, expected):
    result = single_python_launcher(source, cwd='src', inventory=INVENTORY)
    assert result['argv'] == expected
    assert result['cwd'] == 'src'
    assert result['source_path'] == ('src/package/train.py' if '-m' in expected else 'src/train.py')
    assert result['line'] == 2
    assert result['quote'] in source


def test_literal_dictionary_builder_preserves_actual_assignment_not_unused_loop_variable():
    source = """import sys, os, copy, json, datetime
opt = dict()
opt['dataset'] = '../data/example'
opt['hidden_dim'] = 16
opt['lr'] = 0.0047
opt['decay'] = 5e-4
opt['epoch'] = 400
def generate_command(opt):
    cmd = 'python train.py'
    for opt, val in opt.items():
        cmd += ' --' + opt + ' ' + str(val)
    return cmd
def run(opt):
    opt_ = copy.deepcopy(opt)
    os.system(generate_command(opt_))
for k in range(1):
    seed = k + 21
    opt['seed'] = 1
    run(opt)
"""
    result = single_python_launcher(source, cwd='src', inventory=INVENTORY)
    assert result['argv'] == ['python', 'train.py', '--dataset', '../data/example',
        '--hidden_dim', '16', '--lr', '0.0047', '--decay', '0.0005', '--epoch', '400', '--seed', '1']
    assert result['quote'] == 'os.system(generate_command(opt_))'


def test_literal_subprocess_directory_is_relative_to_original_launcher_directory():
    source = "import subprocess\nsubprocess.run(['python', 'train.py'], cwd='src')"
    result = single_python_launcher(source, inventory=INVENTORY)
    assert result['cwd'] == 'src' and result['source_path'] == 'src/train.py'


@pytest.mark.parametrize('source', [
    "import os\nfor k in range(3):\n    os.system('python train.py --seed 1')",
    "import os\nos.system('python train.py')\nos.system('python train.py')",
    "from helper import train\nimport os\ntrain(400)\nos.system('python train.py')",
    "import helper, os\nhelper.run_experiment(400)\nos.system('python train.py')",
    "import os\nmodel.fit(data)\nos.system('python train.py')",
    "import os\nos.system(command_from_user)",
    "import os\nos = custom_process\nos.system('python train.py')",
    "import os\nos.system = custom_launch\nos.system('python train.py')",
    "import os\ndef unused():\n    os.system('python train.py')",
    "import os\nif False:\n    os.system('python train.py')",
    "import os\nif unknown_condition:\n    os.system('python train.py')",
    "import os\nstatus = os.system('python train.py')\nif status == 0:\n    print('success')",
    "import os\nclass Trainer:\n    pass\nos.system('python train.py')",
    "import os\n@decorator\ndef setup():\n    pass\nos.system('python train.py')",
    "import os\nos.system('python train.py && echo done')",
    "import subprocess\nsubprocess.run(['python', 'train.py'], env=custom_env)",
    "import subprocess\nsubprocess.run(['python', 'train.py'], cwd='../outside')",
    "import os\nos.system('python missing.py')",
    "import os\nos.system('echo python train.py')",
    "import os\n__builtins__ = {}\nos.system('python train.py')",
    "import os\ncmd = 'python train.py --epochs 1'\ndef outer():\n    cmd = 'python train.py --epochs 400'\n    def inner():\n        os.system(cmd)\n    inner()\nouter()",
    "import os\ncmd = 'python train.py --epochs 1'\ndef run():\n    os.system(cmd)\n    cmd = 'python train.py --epochs 400'\nrun()",
    "import os\ndef run():\n    os.system(str('python train.py'))\n    str = 1\nrun()",
    "import os\nd = {'epoch': 1}\nitems = d.items()\nd['epoch'] = 400\ncmd = 'python train.py'\nfor k,v in items:\n    cmd += ' --' + k + ' ' + str(v)\nos.system(cmd)",
    "import os\nd = {'epoch': 1}\ncmd = 'python train.py'\nfor k,v in d.items():\n    d[k] = 400\n    cmd += ' --' + k + ' ' + str(v)\nos.system(cmd)",
    "import os, copy\nd = {'values': {'epoch': 1}}\nx = copy.copy(d)\nx['values']['epoch'] = 400\nos.system('python train.py --epochs ' + str(d['values']['epoch']))",
    "import os\nos.system('python train.py --value ' + str({'module': os}))",
    "import subprocess\nsubprocess.run('python train.py')",
    "import subprocess\nsubprocess.run('python train.py', shell=True)",
    "import subprocess\nsubprocess.Popen(['python', 'train.py'], check=True)",
    "import subprocess\nsubprocess.Popen(['python', 'train.py'], capture_output=True)",
    "import os\nos.system('python train.py --epochs 400 # --epochs 1')",
    "import os\nos.system('python train.py --data *.csv')",
])
def test_unknown_native_training_batch_and_dead_launches_remain_untouched(source):
    assert single_python_launcher(source, cwd='src', inventory=INVENTORY) is None


@pytest.mark.parametrize('name', ['src/os.py', 'os/__init__.py', 'src/subprocess.py', 'src/subprocess/__init__.py'])
def test_local_stdlib_name_cannot_establish_a_standard_process_launcher(name):
    assert single_python_launcher("import os\nos.system('python train.py')", cwd='src',
                                  inventory={*INVENTORY, name}) is None


def test_analysis_is_bounded_without_running_large_author_loops():
    assert single_python_launcher("import os\nfor k in range(1000000000):\n    os.system('python train.py')",
                                  cwd='src', inventory=INVENTORY) is None


def test_ambiguous_module_file_and_package_do_not_supply_a_child_source():
    assert single_python_launcher("import subprocess\nsubprocess.run(['python', '-m', 'package.train'])",
        cwd='src', inventory={*INVENTORY, 'src/package/train/__main__.py'}) is None
