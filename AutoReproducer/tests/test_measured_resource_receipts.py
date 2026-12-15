"""Receipts from the author run drive the assessment; nothing is projected twice."""
from src.resource_assessment import apply_measured_execution, study_recommendation

MIB = 1024 ** 2
GIB = 1024 ** 3


def resource_result(**overrides):
    result = {'version': 1, 'device': 'cpu', 'method': 'static',
              'host': {'logical_cpus': 8, 'total_ram_bytes': 32 * GIB,
                       'available_ram_bytes': 16 * GIB, 'gpus': [], 'gpu_status': 'none'},
              'workload': {}, 'probe': {'status': 'not_requested'},
              'recommendation': {'status': 'unknown'},
              'options': {'mode': 'run', 'probe': False, 'budget_seconds': 900,
                          'max_candidates': 3, 'vram_mib': None},
              'estimate': {'per_run_seconds': None, 'total_seconds': None,
                           'peak_ram_bytes': None, 'peak_vram_bytes': None,
                           'repeat_count': 2, 'steps_per_run': None, 'steps_per_epoch': None}}
    result.update(overrides)
    return result


def measured_step(identifier, elapsed_s, ram=MIB, vram=None):
    return {'id': identifier, 'kind': 'train', 'success': True, 'elapsed_s': elapsed_s,
            'measurement': {'status': 'measured', 'peak_ram_bytes': ram, 'peak_vram_bytes': vram,
                            'samples': 3, 'ram_samples': 3, 'vram_samples': 0}}


def test_separate_train_steps_are_counted_as_separate_runs():
    result = apply_measured_execution(resource_result(), {'steps': [
        measured_step('train', 30.0, 300 * MIB),
        measured_step('train_repeat', 42.0, 320 * MIB)]})
    actual = result['actual']
    assert result['method'] == 'measured_run'
    assert actual['elapsed_s'] == 72.0 and actual['runs'] == 2
    assert actual['per_run_seconds'] == 36.0
    assert actual['peak_ram_bytes'] == 320 * MIB and actual['peak_vram_bytes'] is None
    assert actual['step_ids'] == ['train', 'train_repeat']
    # The range keeps both observed peaks instead of collapsing them into one value.
    assert result['estimate']['peak_ram_bytes'] == [300 * MIB, 320 * MIB]
    assert result['recommendation']['status'] == 'likely_runnable'


def test_one_step_that_loops_internally_divides_by_the_declared_repeats():
    result = apply_measured_execution(resource_result(), {'steps': [measured_step('train', 100.0)]},
                                      plan={'capture': {'expected_optimizer_steps': 500}})
    assert result['actual']['runs'] == 2          # estimate.repeat_count, one command
    assert result['actual']['per_run_seconds'] == 50.0
    assert result['actual']['steps'] == 500


def test_a_step_without_memory_readings_still_reports_its_wall_time():
    result = apply_measured_execution(resource_result(), {'steps': [
        {'id': 'train', 'kind': 'train', 'success': True, 'elapsed_s': 12.5,
         'measurement': {'status': 'unavailable', 'peak_ram_bytes': None,
                         'peak_vram_bytes': None, 'samples': 0,
                         'reason': '进程在首次采样前已结束'}}]})
    assert result['method'] == 'measured_run'
    assert result['actual']['elapsed_s'] == 12.5
    assert result['actual']['peak_ram_bytes'] is None
    # The receipt keeps the reason so the report can say why the peak is absent.
    assert result['actual']['measurement']['reason'] == '进程在首次采样前已结束'


def test_a_failed_or_missing_train_step_leaves_the_static_assessment_alone():
    before = resource_result()
    for execution in ({'steps': [{'id': 'train', 'kind': 'train', 'success': False,
                                  'elapsed_s': 4.0}]},
                      {'steps': []}, {}):
        result = apply_measured_execution(resource_result(), execution)
        assert result == before


def test_a_measured_peak_above_the_free_memory_is_an_observation_not_a_projection():
    result = apply_measured_execution(
        resource_result(host={'logical_cpus': 8, 'available_ram_bytes': 1 * GIB,
                              'gpus': [], 'gpu_status': 'none'}),
        {'steps': [measured_step('train', 10.0, 2 * GIB)]})
    recommendation = result['recommendation']
    assert recommendation['status'] == 'insufficient_memory'
    assert recommendation['reason'] == '本次实测内存峰值超过本机当前可用内存。'


def test_study_sizing_uses_the_measured_run_instead_of_a_missing_projection():
    profile = {'search_space': {}, 'parameters': {}}
    projected = study_recommendation(resource_result(), profile)
    assert projected['status'] == 'budget_unmeasured' and projected['baseline_s'] is None
    measured = study_recommendation(
        apply_measured_execution(resource_result(), {'steps': [measured_step('train', 60.0)]}), profile)
    assert measured['baseline_s'] == 30.0
    assert measured['status'] == 'budget_insufficient'
