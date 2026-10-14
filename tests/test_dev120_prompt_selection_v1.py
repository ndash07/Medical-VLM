"""Synthetic protocol/engine tests: no real model, data transfer or GPU launch."""
import copy
import inspect
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from cxreason.path1.evidence_controls import CallBudget
from cxreason.path1.evidence_prompt_selection_v1 import (
    CANDIDATES, render_query, run_prompt_trace, select_candidate, selection_metrics,
    validate_allocation, validate_development_labels,
)
from cxreason.path1.experiment_suite import Evidence, PublicCase, PublicStage, digest, run_trace
from scripts import run_dev120_prompt_selection_v1 as driver

GENERATION = {'image_size': 1024, 'max_new_tokens': 4096}


def fixture_case(dicom='case', patient='patient', task='inclusion', images=()):
    initial = PublicStage('init', 'init', 'Choose (a) Correct (b) Wrong', images)
    turns = tuple(PublicStage(key, stage, 'Choose (a) Correct (b) Wrong', images)
                  for key, stage in (('criteria_0', 'criteria'), ('bodypart_0', 'bodypart'),
                                     ('bodypart_1', 'bodypart'), ('measurement', 'measurement'),
                                     ('final', 'final')))
    return PublicCase(task, dicom, patient, initial, turns)


def public_provider(case, turn, history):
    return Evidence(public={'quantity': .4, 'unknown': None, 'current_stage': turn.scorer_stage},
                    expected=('a',), available=True, source='synthetic')


class FakeGenerator:
    def __init__(self, *args):
        self.calls = 0
        self.records = []

    def __call__(self, case, turn, query, images, history, sample, sampled):
        self.calls += 1
        request = {'task': case.task, 'dicom': case.dicom, 'key': turn.key,
                   'query': query, 'images': list(images), 'history': copy.deepcopy(history),
                   'sample': sample, 'sampled': sampled, 'sampling_seed': None,
                   'settings': GENERATION.copy(), 'image_hashes': {p: 'image-sha' for p in
                       set(images) | {p for r in history for p in r['images']}}}
        letter = 'b' if turn.key == 'init' or (
            turn.scorer_stage == 'bodypart' and 'CURRENT QUESTION:' not in query) else 'a'
        result = {'request': request, 'request_sha256': digest(request),
                  'response': 'FINAL ANSWER: (' + letter + ') ' + ('Correct' if letter == 'a' else 'Wrong'),
                  'input_tokens': 5, 'output_tokens': 3, 'model_seconds': 0,
                  'fresh_physical_request': True}
        self.records.append(copy.deepcopy(result))
        return result


def prefix(case):
    return [{'key': 'init', 'question': case.initial.question, 'images': list(case.initial.image_paths),
             'response': 'FINAL ANSWER: (b) Wrong'}]


def trace(candidate='current_task', case=None):
    case = case or fixture_case()
    return case, run_prompt_trace(case=case, prefix=prefix(case), candidate=candidate,
                                  generate=FakeGenerator(), provider=public_provider)


def test_original_candidate_exactly_reproduces_parent_query_images_and_histories():
    case = fixture_case(images=('radiograph',))
    old_generator, new_generator = FakeGenerator(), FakeGenerator()
    old = run_trace(case=case, arm='vlm_plus_evidence', prefix=prefix(case), generate=old_generator,
                    provider=public_provider, budget=CallBudget(None))
    new = run_prompt_trace(case=case, prefix=prefix(case), candidate='original',
                           generate=new_generator, provider=public_provider)
    assert old['outputs'] == new['outputs'] and old['actions'] == new['actions']
    assert old_generator.records == new_generator.records


@pytest.mark.parametrize('candidate', CANDIDATES)
def test_every_candidate_keeps_public_json_and_verbatim_current_options(candidate):
    turn = fixture_case().turns[0]
    evidence = public_provider(None, turn, [])
    query = render_query(candidate, turn, evidence)
    assert json.dumps(evidence.public, sort_keys=True) in query
    assert turn.question in query
    assert '"expected"' not in query


@pytest.mark.parametrize('private', ['answer', 'reference_answer', 'score', 'expected'])
def test_private_or_controller_option_in_nested_public_evidence_is_rejected(private):
    turn = fixture_case().turns[0]
    with pytest.raises(ValueError, match='Private'):
        render_query('current_task', turn, Evidence(public={'nested': [{private: 'a'}]}))


def test_unknown_prompt_candidate_is_rejected():
    with pytest.raises(ValueError):
        render_query('fourth_unplanned', fixture_case().turns[0], Evidence())


def test_generator_chooses_answers_not_controller_expected_option():
    _, record = trace('original')
    assert any('(b)' in r['response'] for r in record['outputs'])
    assert all(a['action'] == 'EVIDENCE_CONDITIONED_GENERATE' for a in record['actions'])
    assert len(record['calls']) == 5


def test_no_turn_or_evidence_image_is_truncated_from_history():
    case = fixture_case(images=('radiograph', 'candidate'))
    generator = FakeGenerator()
    evidence = lambda c, t, h: Evidence(public={}, images=('predicted-mask',))
    initial = prefix(case)
    run_prompt_trace(case=case, prefix=initial, candidate='compare_options',
                     generate=generator, provider=evidence)
    for index, call in enumerate(generator.records):
        assert len(call['request']['history']) == index + 1
        assert call['request']['images'] == ['radiograph', 'candidate', 'predicted-mask']
        for old in call['request']['history'][1:]:
            assert old['images'] == ['radiograph', 'candidate', 'predicted-mask']
    assert initial == prefix(case)


def test_conditional_evidence_uses_the_new_accepted_measurement():
    seen = []
    def evidence(c, t, h):
        if t.key == 'final':
            seen.append(h[-1]['response'])
        return public_provider(c, t, h)
    case = fixture_case()
    run_prompt_trace(case=case, prefix=prefix(case), candidate='current_task',
                     generate=FakeGenerator(), provider=evidence)
    assert seen == ['FINAL ANSWER: (a) Correct']


def row(dicom='c', task='one', complete=False, depth=0, anatomy=False):
    return {'task': task, 'dicom': dicom, 'complete': complete,
            'prefix_depth': depth, 'anatomy_correct': anatomy}


def test_all_ties_prefer_the_original_prompt_independent_of_dict_order():
    outcomes = {name: [row()] for name in reversed(CANDIDATES)}
    assert select_candidate(outcomes)[0] == 'original'


def test_completion_has_priority_over_depth_and_anatomy():
    values = {'original': [row(complete=True)], 'current_task': [row(depth=4, anatomy=True)],
              'compare_options': [row()]}
    assert select_candidate(values)[0] == 'original'


def test_zero_completion_tie_uses_depth_without_changing_objective():
    values = {'original': [row()], 'current_task': [row(depth=2)],
              'compare_options': [row(depth=1, anatomy=True)]}
    assert select_candidate(values)[0] == 'current_task'


def test_anatomy_breaks_completion_and_depth_ties():
    values = {'original': [row()], 'current_task': [row()],
              'compare_options': [row(anatomy=True)]}
    assert select_candidate(values)[0] == 'compare_options'


def test_macro_selection_is_not_pooled_case_accuracy():
    values = [row('a', 'small', complete=True)] + [row(str(i), 'large') for i in range(9)]
    assert selection_metrics(values)[0] == .5
    assert select_candidate({name: values for name in CANDIDATES})[1]['original']['exact_selection_key'][0] == '1/2'


@pytest.mark.parametrize('bad', ['missing_candidate', 'duplicate', 'different_cohort'])
def test_selection_rejects_missing_candidates_duplicates_or_changed_cohorts(bad):
    values = {name: [row()] for name in CANDIDATES}
    if bad == 'missing_candidate':
        values.pop('original')
    elif bad == 'duplicate':
        values['current_task'].append(row())
    else:
        values['compare_options'] = [row('other')]
    with pytest.raises(RuntimeError):
        select_candidate(values)


def test_no_evaluation_case_can_enter_development_label_selection():
    case = fixture_case()
    labels = [{'task': case.task, 'dicom': case.dicom,
               'answers': {t.key: '(a) Correct' for t in [case.initial, *case.turns]}}]
    assert validate_development_labels([case], labels)
    with pytest.raises(RuntimeError, match='exactly the development'):
        validate_development_labels([case], labels + [{**labels[0], 'dicom': 'evaluation'}])


def test_missing_reference_turn_is_rejected():
    case = fixture_case()
    with pytest.raises(RuntimeError, match='Incomplete'):
        validate_development_labels([case], [{'task': case.task, 'dicom': case.dicom, 'answers': {}}])


def test_patient_overlap_and_duplicate_public_allocation_are_rejected():
    case = fixture_case()
    with pytest.raises(RuntimeError, match='patient overlap'):
        validate_allocation([case], [fixture_case('other')], 1, 1)
    with pytest.raises(RuntimeError, match='Duplicate'):
        validate_allocation([case, case], [], 2, 0)


def test_prompt_audit_accepts_the_exact_generated_record():
    case, record = trace()
    record['policy_sha256'] = 'fixed'
    driver.audit_prompt_record(case, record, 'current_task', prefix(case), public_provider,
                               'fixed', GENERATION, {})


@pytest.mark.parametrize('bad', ['query', 'history', 'images', 'settings', 'action', 'private_access', 'replay'])
def test_prompt_audit_rejects_changed_inputs_histories_settings_or_replayed_suffix(bad):
    case, record = trace()
    record['policy_sha256'] = 'fixed'
    call = record['calls'][0]
    if bad == 'query':
        call['request']['query'] += 'Tampered'
    elif bad == 'history':
        call['request']['history'] = []
    elif bad == 'images':
        call['request']['images'] = ['extra-mask']
    elif bad == 'settings':
        call['request']['settings'] = {'max_new_tokens': 1}
    elif bad == 'action':
        record['actions'].pop()
    elif bad == 'private_access':
        record['label_access_during_execution'] = True
    else:
        call['fresh_physical_request'] = False
    call['request_sha256'] = digest(call['request'])
    with pytest.raises(RuntimeError):
        driver.audit_prompt_record(case, record, 'current_task', prefix(case), public_provider,
                                   'fixed', GENERATION, {})


def test_development_and_evaluation_inference_functions_never_decode_labels():
    for method in (driver.develop, driver.evaluate):
        source = inspect.getsource(method)
        assert "read(parent / 'development_labels.json')" not in source
        assert "read(parent / 'evaluation_labels.json')" not in source
        assert 'outcome(' not in source and 'score_choice' not in source


def test_evaluation_scoring_checks_the_complete_seal_before_label_values(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, 'verify_selection', lambda *a: ({}, {}))
    monkeypatch.setattr(driver, 'cases', lambda *a: [fixture_case()])
    original_read = driver.read
    def guarded(path):
        if Path(path).name == 'evaluation_labels.json':
            raise AssertionError('Evaluation references decoded before complete seal')
        return original_read(path)
    monkeypatch.setattr(driver, 'read', guarded)
    with pytest.raises(FileNotFoundError):
        driver.score_evaluation(tmp_path / 'extension', tmp_path, tmp_path, 'sha')


def test_source_or_protocol_drift_is_rejected(tmp_path, monkeypatch):
    study = tmp_path / 'study'
    protocol = {'source_files': {}, 'inherited_sources': {}, 'parent_files': {}}
    driver.write(study / 'protocol.json', protocol)
    driver.write(study / 'protocol_seal.json', {'files': {'protocol.json': driver.sha(study / 'protocol.json')}})
    driver.write(study / 'protocol.json', {**protocol, 'tampered': True})
    with pytest.raises(RuntimeError, match='drifted'):
        driver.verify_protocol(study, tmp_path)


def test_changed_image_fingerprint_is_rejected():
    case, record = trace(case=fixture_case(images=('radiograph',)))
    record['policy_sha256'] = 'fixed'
    with pytest.raises(RuntimeError, match='fingerprints'):
        driver.audit_prompt_record(case, record, 'current_task', prefix(case), public_provider,
                                   'fixed', GENERATION, {'radiograph': 'different'})


def test_missing_development_seal_prevents_reference_access(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, 'verify_protocol', lambda *a: {})
    def forbidden(*args):
        raise AssertionError('References must not be read')
    monkeypatch.setattr(driver, 'validate_development_labels', forbidden)
    with pytest.raises(FileNotFoundError):
        driver.select(tmp_path, tmp_path)


def test_selection_cannot_be_overwritten_or_repeated_after_evaluation(tmp_path):
    (tmp_path / 'evaluation').mkdir()
    with pytest.raises(RuntimeError, match='no reselection'):
        driver.select(tmp_path, tmp_path)
    with pytest.raises(RuntimeError, match='replace'):
        driver.sealed_write(tmp_path / 'evaluation', {})


def test_protocol_declares_only_the_bounded_prompt_followup():
    spec = driver.read(driver.ROOT / driver.CONFIG)
    assert spec['development_templates'] == list(CANDIDATES)
    assert spec['prior_evaluation_results_inspected'] and not spec['untouched_validation']
    assert not spec['automatic_launch'] and not spec['manuscript_updates']
    assert spec['changed'] == 'evidence_user_query_template_only'
    assert spec['development']['maximum_candidates'] == 3
    assert spec['evaluation']['new_suffix_calls'] == 5226


def test_synthetic_complete_lifecycle_seals_selects_and_evaluates_without_real_model(tmp_path, monkeypatch):
    study, parent = tmp_path / 'extension', tmp_path / 'parent'
    study.mkdir()
    parent.mkdir()
    dev = [fixture_case('dev', 'dev-patient')]
    evaluation = [fixture_case('eval', 'eval-patient')]
    spec = {'parent_policy_sha256': 'fixed', 'parent_generation_settings': GENERATION}
    monkeypatch.setattr(driver, 'verify_protocol', lambda *a: spec)
    monkeypatch.setattr(driver, 'inference_checks', lambda *a: spec)
    monkeypatch.setattr(driver, 'cases', lambda p, phase: dev if phase == 'development' else evaluation)
    monkeypatch.setattr(driver, 'provider', lambda p: public_provider)
    monkeypatch.setattr(driver, 'input_hashes', lambda p: {})
    monkeypatch.setattr(driver, 'GPUGenerator', FakeGenerator)
    driver.write(study / 'protocol.json', spec)
    labels = [{'task': c.task, 'dicom': c.dicom,
               'answers': {t.key: '(a) Correct' for t in [c.initial, *c.turns]}} for c in dev]
    driver.write(parent / 'development_labels.json', labels)
    driver.develop(study, parent)
    for name in CANDIDATES:
        driver.verify_cohort_seal(study / 'development' / name, dev)
    driver.select(study, parent)
    assert driver.read(study / 'selection.json')['selected_candidate'] == 'current_task'
    assert not driver.read(study / 'selection.json')['evaluation_label_values_read']
    chosen_sha = driver.sha(study / 'selection.json')
    with pytest.raises(RuntimeError, match='SHA'):
        driver.verify_selection(study, parent, 'wrong')
    case = evaluation[0]
    generator = FakeGenerator()
    initial = generator(case, case.initial, case.initial.question, (), [], 0, False)
    native = run_trace(case=case, arm='native', prefix=driver.initial_prefix(case, initial),
                       generate=generator, provider=public_provider, budget=CallBudget(None))
    native.update(initial_call=initial, policy_sha256='fixed')
    driver.frozen.save_case(parent / 'evaluation/native', driver.record_path(case), native)
    driver.evaluate(study, parent, chosen_sha)
    driver.verify_cohort_seal(study / 'evaluation', evaluation)
    record = driver.get_record(study / 'evaluation', case)
    assert record['prefix'] == native['prefix'] and len(record['calls']) == len(case.turns)
    # Initial diagnosis is wrong, but every scored suffix answer is correct.
    assert driver.outcome(case, record, {t.key: '(a) Correct' for t in case.turns})['complete']
    local_parent = tmp_path / 'local'
    answers = [{'task': case.task, 'dicom': case.dicom,
                'answers': {t.key: '(a) Correct' for t in [case.initial, *case.turns]}}]
    driver.write(local_parent / 'evaluation_labels.json', answers)
    driver.write(parent / 'transfer.json', {
        'evaluation_labels_sha256': driver.sha(local_parent / 'evaluation_labels.json')})
    original_outcome = driver.outcome(case, native, answers[0]['answers'])
    original = {name: [original_outcome] for name in (
        'native', 'vlm_plus_evidence', 'always_tool', 'selective_tool')}
    driver.write(local_parent / 'scoring/outcomes.json', original)
    driver.write(local_parent / 'scoring/summary.json', {})
    driver.write(local_parent / 'scoring/provenance.json', {
        'policy_sha256': 'fixed',
        'outcomes_sha256': driver.sha(local_parent / 'scoring/outcomes.json'),
        'summary_sha256': driver.sha(local_parent / 'scoring/summary.json')})
    spec.update(claim_scope='synthetic', evaluation={
        'comparators': list(original), 'bootstrap_seed': 20261010})
    driver.score_evaluation(study, parent, local_parent, chosen_sha)
    report = driver.read(study / 'scoring/summary.json')
    assert report['completed'] == 1 and report['cases'] == 1
    assert report['new_suffix_calls'] == 5 and report['standalone_logical_calls'] == 6
    assert report['original_results_preserved'] and not report['untouched_validation']
    assert set(report['contrasts']) == set(original)
    driver.verify_files(study / 'scoring', driver.read(study / 'scoring/seal.json')['files'])
