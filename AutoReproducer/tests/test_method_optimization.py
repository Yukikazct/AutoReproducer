"""Protect selection/confirmation boundaries and metric direction with tiny fixtures."""
import json
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.method_profiles import method_profile
from src.method_adapters import digest, write_json, SirenAdapter
from src.method_optimization import confirmed_gain, validate_candidates, Study


@pytest.mark.parametrize("method,baseline,candidate,expected", [
    ("siren",30.,30.2,True),("siren",30.,30.05,False),("siren",30.,29.,False),
    ("neural_ode",1.,.98,True),("neural_ode",1.,.995,False),("neural_ode",1.,1.1,False),
    ("neural_ode",0.,0.,False),("siren",30.,float('nan'),False),
])
def test_confirmation_uses_correct_units_direction_and_finite_values(method,baseline,candidate,expected):
    assert confirmed_gain(method,baseline,candidate) is expected


@pytest.fixture
def study_harness(tmp_path,monkeypatch):
    events=[]
    state={"candidate_value":31.,"holdout_candidate":30.2,"remaining":7200}
    class FakeStudy:
        def __init__(self,*args,**kwargs):
            self.profile=deepcopy(args[1]); self.profile["parameters"]["protocol"]="pixel_holdout"
            self.contract={"pixel_split_seed":1729,"pixel_fractions":[.8,.1,.1]}
            self.metric="psnr"; self.direction=1; self.contract_hash="frozen";self.selection_closed=False
            self.profile=deepcopy(args[1]);self.contract={"base_profile":self.profile}
        def remaining(self): return state["remaining"]
        def train(self,label,seed=2021,candidate=None,reserve_s=0):
            saved=json.loads((tmp_path/'optimization.json').read_text(encoding='utf-8'))
            assert saved['status']=='running'
            events.append(("train",label,reserve_s))
            if state.get('interrupt_at')==label:
                raise state.get('exception',KeyboardInterrupt)('stopped')
            if label in state.get('remaining_after', {}):
                state['remaining'] = state['remaining_after'][label]
            metrics={"psnr":state["candidate_value"] if candidate else 30.}
            return {"label":label,"candidate":candidate,"status":"completed","metrics":metrics,
                    "validation":{"metrics_comparison":{"actual":metrics}},
                    "elapsed_s": state.get('elapsed', {}).get(label, .1)}
        def holdout(self,label):
            assert self.selection_closed
            assert any(e[1]=="candidate_2022" for e in events)
            events.append(("holdout",label))
            if state.get('interrupt_at')=='holdout_'+label:
                raise state.get('exception',KeyboardInterrupt)('stopped')
            return state["holdout_candidate"] if label.startswith("candidate") else 30.
    monkeypatch.setattr("src.method_optimization.Study",FakeStudy)
    def advice(*args,**kwargs):
        if "remaining_after_advice" in state:
            state["remaining"] = state["remaining_after_advice"]
        return {"status":"suggested","suggestions":[{"parameter":"learning_rate","value":.0002,"status":"untested"}],"calls":1}
    monkeypatch.setattr("src.method_optimization.suggest",advice)
    def run():
        return validate_candidates(SimpleNamespace(llm=object()),method_profile("siren_camera_quick"),
                                   {"run_dir":str(tmp_path),"method_sources":[]},{},time.monotonic(),lambda e:None)
    state['run_dir']=tmp_path
    return run,state,events


def test_holdout_waits_for_selection_and_both_confirmation_trainings(study_harness):
    run,state,events=study_harness
    result=run()
    assert result["optimized"] and result["status"]=="validated_gain"
    assert [r["seed"] for r in result["confirmation"]]==[2021,2022]
    assert len([e for e in events if e[0]=="holdout"])==4
    assert ("train","candidate_1_2021",2400) in events


def test_adaptive_study_uses_the_measured_shortlist_without_an_llm(study_harness, monkeypatch):
    _, state, events = study_harness
    monkeypatch.setattr("src.method_optimization.suggest", lambda *a, **k: pytest.fail("LLM was called"))
    decision = {"reserve_s": 55, "candidates": [{"parameter": "learning_rate", "value": .0002,
                                                 "estimate_s": 35}]}
    result = validate_candidates(SimpleNamespace(llm=None), method_profile("siren_camera_quick"),
                                 {"run_dir": str(state['run_dir'])}, {"budget_seconds": 180},
                                 time.monotonic(), lambda e: None, adaptive=decision)
    assert result["status"] == "validated_gain"
    assert result["resource_plan"] == decision
    assert ("train", "baseline_2021", 55) in events
    assert ("train", "candidate_1_2021", 55) in events
    assert len(result["trials"]) == 1


@pytest.mark.parametrize(('slow_trial', 'elapsed', 'remaining', 'phase', 'reserve', 'training_count'), [
    ('baseline_2021', 30, 90, 'candidate_training', 85, 1),
    ('candidate_1_2021', 35, 60, 'confirmation_training', 70, 2),
])
def test_full_trial_time_can_narrow_search_and_preserve_paired_confirmation(
        study_harness, slow_trial, elapsed, remaining, phase, reserve, training_count):
    _, state, events = study_harness
    state.update(elapsed={slow_trial: elapsed}, remaining_after={slow_trial: remaining})
    decision = {'baseline_s': 10, 'reserve_s': 45, 'candidates': [
        {'parameter': 'learning_rate', 'value': .0002, 'estimate_s': 10}]}
    result = validate_candidates(SimpleNamespace(llm=None), method_profile('siren_camera_quick'),
                                 {'run_dir': str(state['run_dir'])}, {'budget_seconds': 180},
                                 time.monotonic(), lambda e: None, adaptive=decision)
    assert result['status'] == 'budget_insufficient' and not result['optimized']
    assert result['resource_plan'] == decision and result['baseline'] == {'psnr': 30.}
    check = result['budget_checks'][-1]
    assert check['phase'] == phase and check['reserve_s'] == reserve and not check['admitted']
    assert len(events) == training_count and all(event[0] == 'train' for event in events)
    assert result['confirmation_training'] == result['confirmation'] == []


def test_winning_validation_score_is_not_enough(study_harness):
    run,state,events=study_harness
    state["holdout_candidate"]=30.01
    result=run()
    assert not result["optimized"]
    assert result["status"]=="tested_no_gain"


@pytest.mark.parametrize(('remaining', 'confirmed'), [(45, True), (43, False)])
def test_pruned_expensive_candidate_does_not_set_a_cheaper_winners_confirm_budget(
        study_harness, remaining, confirmed):
    from src.resource_assessment import budget_candidates

    _, state, events = study_harness
    profile = {'parameters': {'batch_time': 10}, 'search_space': {'batch_time': [5, 40]}}
    assessment = {'options': {'max_candidates': 2}, 'probe': {'evaluation_s': 3}}
    plan = budget_candidates(assessment, profile, 10, 180, {})
    assert [c['estimate_s'] for c in plan['candidates']] == [10, 40]
    assert plan['reserve_s'] == 74
    state.update(elapsed={'baseline_2021': 10, 'candidate_1_2021': 10},
                 remaining_after={'baseline_2021': 60, 'candidate_1_2021': remaining})
    result = validate_candidates(SimpleNamespace(llm=None), method_profile('siren_camera_quick'),
                                 {'run_dir': str(state['run_dir'])}, {'budget_seconds': 180},
                                 time.monotonic(), lambda e: None, adaptive=plan)
    checks = result['budget_checks']
    assert [(check['reserve_s'], check['admitted']) for check in checks] == [
        (44, True), (74, False), (44, confirmed)]
    assert result['status'] == ('validated_gain' if confirmed else 'budget_insufficient')
    assert len([event for event in events if event[0] == 'holdout']) == (4 if confirmed else 0)


def test_short_trial_cannot_spend_the_launch_margin_for_an_existing_winner(study_harness):
    from src.resource_assessment import budget_candidates

    _, state, events = study_harness
    profile = method_profile('siren_camera_quick')
    plan = budget_candidates({'options': {'max_candidates': 2}, 'probe': {}}, profile, 2, 60, {})
    state['remaining_after'] = {'candidate_1_2021': plan['reserve_s'] + 4}
    result = validate_candidates(SimpleNamespace(llm=None), profile, {'run_dir': str(state['run_dir'])},
                                 {'budget_seconds': 60}, time.monotonic(), lambda e: None, adaptive=plan)
    assert [row['admitted'] for row in result['budget_checks']] == [True, False, True]
    assert result['budget_checks'][1]['estimate_s'] == 5 and plan['candidates'][1]['estimate_s'] == 2
    assert [row[1] for row in events if row[0] == 'train'] == [
        'baseline_2021', 'candidate_1_2021', 'baseline_2022', 'candidate_2022']
    assert result['status'] == 'validated_gain'


def test_no_validation_improvement_never_opens_holdout(study_harness):
    run,state,events=study_harness
    state["candidate_value"]=29.
    result=run()
    assert not result["optimized"] and not result["confirmation"]
    assert not any(e[0]=="holdout" for e in events)


def test_reserve_is_enforced_before_starting(study_harness):
    run,state,events=study_harness
    state["remaining"]=2349.4
    result=run()
    assert result["status"]=="budget_insufficient" and not events
    assert "39.2 分钟" in result["reason"] and "预留 40 分钟" in result["reason"]
    assert "基线结果已保留" in result["reason"] and "候选尚未完成全部验证" in result["reason"]


def test_advice_consuming_candidate_budget_preserves_baseline_and_explains_stop(study_harness):
    run,state,events=study_harness
    state["remaining_after_advice"] = 2350
    result=run()
    assert result["status"] == "budget_insufficient" and not result["optimized"]
    assert result["baseline"] == {"psnr": 30.}
    assert events == [("train", "baseline_2021", 0)]
    assert not result["trials"] and not result["confirmation"]
    assert "39.2 分钟" in result["reason"] and "预留 40 分钟" in result["reason"]
    assert "基线结果已保留" in result["reason"] and "候选尚未完成全部验证" in result["reason"]
    saved=json.loads((state['run_dir']/'optimization.json').read_text(encoding='utf-8'))
    assert saved["status"] == "budget_insufficient" and saved["reason"] == result["reason"]


@pytest.mark.parametrize('label', ['baseline_2021','candidate_1_2021','baseline_2022','candidate_2022',
                                  'holdout_baseline_2022','holdout_candidate_1_2021','holdout_candidate_2022'])
@pytest.mark.parametrize('exception', [KeyboardInterrupt, SystemExit])
def test_cancellation_persists_running_phase_and_completed_evidence(study_harness,label,exception):
    run,state,events=study_harness
    state.update(interrupt_at=label,exception=exception)
    with pytest.raises((KeyboardInterrupt,SystemExit)):
        run()
    saved=json.loads((state['run_dir']/'optimization.json').read_text(encoding='utf-8'))
    assert saved['status']=='interrupted' and not saved['optimized']
    assert not any(row.get('status')=='running' for group in ('trials','confirmation_training','confirmation')
                   for row in saved[group])
    if label=='candidate_2022':
        assert saved['trials'][0]['status']=='completed'
        assert saved['confirmation_training'][0]['status']=='completed'
    if label=='holdout_baseline_2022':
        assert [row['seed'] for row in saved['confirmation']]==[2021,2022]
        assert saved['confirmation'][0]['status']=='completed'
        assert saved['confirmation'][1]['status']=='interrupted'
        assert 'candidate' not in saved['confirmation'][1]
    if label=='holdout_candidate_2022':
        assert saved['confirmation'][0]['status']=='completed'
        assert saved['confirmation'][0]['pass']
        assert saved['confirmation'][1]['baseline']==30.
        assert 'candidate' not in saved['confirmation'][1]


@pytest.mark.parametrize('exception,status',[(TimeoutError,'budget_exhausted'),(ValueError,'failed')])
def test_only_real_timeout_reports_budget_exhausted(study_harness,exception,status):
    run,state,events=study_harness
    state.update(interrupt_at='candidate_1_2021',exception=exception)
    result=run()
    assert result['status']==status and not result['optimized']
    assert result['trials'][0]['status']==('timed_out' if exception is TimeoutError else 'failed')


def test_elapsed_total_budget_is_a_real_timeout(study_harness):
    run,state,events=study_harness
    state['remaining']=-1
    assert run()['status']=='budget_exhausted'
    assert not events


def test_real_study_refuses_early_holdout(tmp_path):
    study=Study(SimpleNamespace(),method_profile("siren_camera_quick"),tmp_path,time.monotonic(),7200,lambda e:None)
    with pytest.raises(ValueError,match="禁止留出"):
        study.holdout("anything")


def test_runtime_change_invalidates_frozen_study(tmp_path):
    study=Study(SimpleNamespace(),method_profile("siren_camera_quick"),tmp_path,time.monotonic(),7200,lambda e:None)
    study.contract["metric"]="fake_accuracy"
    with pytest.raises(ValueError,match="协议"):
        study.check_contract()


def test_edited_metric_file_is_not_independent_evidence(tmp_path):
    p=method_profile("siren_camera_quick")
    out=tmp_path/'artifacts';out.mkdir()
    (out/'prediction.npy').write_bytes(b'fixed prediction')
    (out/'checkpoint.pt').write_bytes(b'fixed checkpoint')
    deps=tmp_path/'deps';deps.mkdir()
    write_json(tmp_path/'import_provenance.json',{'torch':'2.5.1+cu121','cuda':'12.1','torchvision':'0.20.1+cu121',
        'modules':{'torch':str(deps/'torch.py')}})
    write_json(out/'training.json',{'parameters':p['parameters'],'steps_completed':500,'losses':[.1]*500,
        'spec_sha256':'spec','prediction_sha256':digest(out/'prediction.npy'),
        'checkpoint_sha256':digest(out/'checkpoint.pt'),'seed':2021,'training_elapsed_s':1})
    metrics={'pass':True,'split':'fit','metrics':{'mse':.001,'psnr':30.},'spec_sha256':'spec',
        'prediction_sha256':digest(out/'prediction.npy')}
    execution={'success':True,'final':{'exit_code':0,'stdout':json.dumps(metrics)},
               'environment':{'dependencies_path':str(deps)}}
    metrics['metrics']['psnr']=99.
    write_json(out/'metrics_fit.json',metrics)
    with pytest.raises(ValueError,match="输出不一致"):
        SirenAdapter().verify(p,execution,tmp_path,{'files':{}},{'files':{}},'spec')


def test_neural_ode_preserves_author_protocol_and_has_no_table_claim():
    p=method_profile('neural_ode_spiral')
    assert p['parameters']['steps']==2000 and p['parameters']['batch_time']==10
    assert p['parameters']['solver']=='dopri5' and p['parameters']['learning_rate']==.001
    assert p['paper']['metrics']=={} and p['dataset']['kind']=='analytic'
