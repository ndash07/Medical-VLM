import copy
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from cxreason.path1.dev120_refit import (
    RefitEvidence, anatomy_selection, fit_policy, numeric_envelope, partition,
)
from cxreason.path1.evidence_controls import CallBudget
from cxreason.path1.experiment_suite import Evidence, PublicCase, PublicStage, run_trace

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / 'configs/path1_dev120_refit_v1.json').read_text())


def row(task, dicom, patient, image):
    return {'task': task, 'dicom': dicom, 'patient_id': patient, 'image_sha256': [image]}


def test_fixed_order_partition_purges_all_tasks_of_development_patients():
    rows = [row('a', 'a0', 'p0', 'x'), row('a', 'a1', 'p1', 'y'),
            row('b', 'b0', 'p2', 'z'), row('b', 'b1', 'p0', 'w'), row('b', 'b2', 'p3', 'v')]
    dev, evaluation, purged = partition(rows, 1)
    assert [r['dicom'] for r in dev] == ['a0', 'b0']
    assert [r['dicom'] for r in evaluation] == ['a1', 'b2']
    assert [r['dicom'] for r in purged] == ['b1']


def test_identical_image_with_different_patient_identifier_is_also_purged():
    dev, evaluation, purged = partition([row('a', 'a0', 'p0', 'same'), row('a', 'a1', 'p1', 'same')], 1)
    assert len(dev) == len(purged) == 1 and not evaluation


@pytest.mark.parametrize('rows', [[], [row('a', 'x', '', 'h')], [row('a', 'x', 'p0', 'h')] * 2])
def test_reject_malformed_partition(rows):
    if not rows:
        # An empty split must not silently be accepted as a valid experiment.
        with pytest.raises(ValueError):
            partition(rows)
    else:
        with pytest.raises(ValueError):
            partition(rows, 1)


def test_numeric_envelope_keeps_full_reference_ranges_without_shrinking():
    samples = [('p1', .4, .5, .6), ('p2', .5, .6, .7), ('p3', .6, .7, .8)]
    fitted = numeric_envelope(samples, 3)
    assert fitted['enabled']
    for _, raw, lo, hi in samples:
        assert raw + fitted['offset'] + fitted['residual_low'] <= lo + 1e-12
        assert raw + fitted['offset'] + fitted['residual_high'] >= hi - 1e-12
    assert fitted['residual_high'] > fitted['residual_low']
    assert 'confidence interval' in fitted['boundary']


def test_numeric_calibration_requires_distinct_patients():
    assert not numeric_envelope([('p1', .4, .5, .6)] * 10, 3)['enabled']
    with pytest.raises(ValueError):
        numeric_envelope([('p1', float('nan'), .4, .5), ('p2', .4, .5, .6), ('p3', .4, .5, .6)], 3)


def inclusion_case(dicom, patient):
    initial = PublicStage('init', 'init', 'Choose (a) Yes (b) No', ('original.png',))
    anatomy = PublicStage('bodypart_0', 'bodypart', 'Choose (a) Lungs (b) Wrong (c) None of the above', ('a.png', 'b.png'))
    measurement = PublicStage('measurement', 'measurement', 'Choose (a) dummy (b) dummy2', ())
    final = PublicStage('final', 'final', 'Choose (a) Yes (b) No', ())
    return PublicCase('inclusion', dicom, patient, initial, (anatomy, measurement, final))


def fixture_data():
    cases = [inclusion_case(str(i), 'p' + str(i)) for i in range(3)]
    features = [{'task': c.task, 'dicom': c.dicom, 'patient_id': c.patient_id,
                 'panels': {'bodypart_0': [{'letter': 'a', 'dice': .92, 'overlay_fraction': .1},
                                         {'letter': 'b', 'dice': .1, 'overlay_fraction': .1}]},
                 'geometry': None} for c in cases]
    labels = [{'task': c.task, 'dicom': c.dicom, 'answers': {'bodypart_0': '(a) Lungs'}} for c in cases]
    spec = copy.deepcopy(SPEC)
    spec['visual_tasks'] = ['inclusion']
    return cases, features, labels, spec


def test_anatomy_fit_uses_only_explicit_development_rows_and_is_deterministic():
    cases, features, labels, spec = fixture_data()
    policy = fit_policy(cases, features, labels, spec)
    gate = policy['tasks']['inclusion']['anatomy']
    assert gate['enabled'] and gate['development_wrong_turns'] == 0
    assert gate['conclusive_patients'] == 3
    assert policy == fit_policy(cases, features, labels, spec)
    assert policy['prior_design_exposure_remains']


def test_adding_one_non_development_label_or_feature_fails_closed():
    cases, features, labels, spec = fixture_data()
    extra_label = {'task': 'inclusion', 'dicom': 'evaluation', 'answers': {'bodypart_0': 'a'}}
    with pytest.raises(ValueError, match='exactly the development'):
        fit_policy(cases, features, labels + [extra_label], spec)
    with pytest.raises(ValueError, match='exactly the visual development'):
        fit_policy(cases, features + [{**features[0], 'dicom': 'evaluation'}], labels, spec)


def test_insufficient_patient_support_disables_gate_instead_of_importing_old_policy():
    cases, features, labels, spec = fixture_data()
    cases = cases[:2]
    policy = fit_policy(cases, features[:2], labels[:2], spec)
    assert not policy['tasks']['inclusion']['anatomy']['enabled']
    assert not policy['tasks']['inclusion']['measurement']['enabled']


def test_empty_displayed_overlay_remains_unknown_not_negative():
    selected, _ = anatomy_selection('inclusion', 'Choose (a) Lungs (b) None of the above',
        [{'letter': 'a', 'dice': 0., 'overlay_fraction': 0.}],
        {'enabled': True, 'min_dice': .5, 'max_special_dice': .4, 'min_dice_margin': .1})
    assert selected is None


def test_uncertain_distractor_prevents_multistructure_certification():
    selected, _ = anatomy_selection('projection', 'Choose (a) Lung (b) Scapula (c) Other',
        [{'letter': 'a', 'lung_dice': .9, 'scapula_dice': .1, 'overlay_fraction': .1},
         {'letter': 'b', 'lung_dice': .3, 'scapula_dice': .3, 'overlay_fraction': .1}],
        {'enabled': True, 'positive': .7, 'negative': .1})
    assert selected is None


def test_provider_has_no_label_argument_or_old_policy_load(monkeypatch):
    cases, features, labels, spec = fixture_data()
    policy = fit_policy(cases, features, labels, spec)
    for feature in features:
        feature.update(source_image_sha256='a' * 64, weights_sha256='b' * 64, crop_box=[0, 0, 10, 10])
    def forbidden(*args, **kwargs):
        raise AssertionError('Runtime must not read an old fitted policy or labels')
    monkeypatch.setattr(Path, 'read_text', forbidden)
    provider = RefitEvidence(policy, lambda c: copy.deepcopy(features[0]), lambda c: ())
    evidence = provider(cases[0], cases[0].turns[0], [])
    assert evidence.expected == ('a',)
    assert evidence.public['current_stage'] == 'bodypart'
    assert evidence.public['current_question'] == cases[0].turns[0].question
    evidence.validate(cases[0].turns[0])


def test_unsupported_task_never_fabricates_visual_support():
    provider = RefitEvidence({'tasks': {}}, lambda *args: pytest.fail('Unexpected visual adapter'), lambda *args: ())
    case = PublicCase('rotation', 'fixture', 'patient', PublicStage('init', 'init', 'Question', ()),
                      (PublicStage('bodypart_0', 'bodypart', 'Choose (a) One', ()),))
    value = provider(case, case.turns[0], [])
    assert not value.available and value.expected is None


def test_changed_target_regenerates_suffix_from_new_accepted_history():
    case = inclusion_case('fixture', 'patient')
    calls = []
    def generate(c, turn, query, images, history, sample, sampled):
        calls.append(copy.deepcopy(history))
        return {'response': 'FINAL ANSWER: (b) Other', 'input_tokens': 1, 'output_tokens': 1}
    provider = lambda c, turn, history: Evidence(public={}, expected=('a',) if turn.scorer_stage == 'bodypart' else None,
                                               available=True, source='synthetic_fixture')
    native = run_trace(case=case, arm='native', prefix=[], generate=generate, provider=provider, budget=CallBudget(None))
    calls.clear()
    changed = run_trace(case=case, arm='selective_tool', prefix=[], generate=generate, provider=provider,
                        budget=CallBudget(None), baseline=native)
    assert changed['actions'][0]['action'] == 'DIRECT_SELECT'
    assert len(calls) == 2
    assert '(a)' in calls[0][-1]['response']


def test_new_protocol_explicitly_discloses_exposure_and_excludes_old_fitted_artifacts():
    assert SPEC['prior_design_exposure_remains'] and not SPEC['clean_room_reconstruction']
    assert 'old fitted thresholds' in SPEC['excluded']
    assert 'evaluation labels' in SPEC['evaluation_labels'].lower() or 'retain locally' in SPEC['evaluation_labels'].lower()
    assert SPEC['split']['per_task'] == 10
    assert SPEC['manuscript_updates'] is False
    assert 'not claimed optimized' in SPEC['evidence_prompt']


def test_run_command_does_not_read_reference_labels():
    import inspect
    from scripts.run_path1_dev120_refit_v1 import run
    source = inspect.getsource(run)
    assert "read(study / 'evaluation_labels.json')" not in source
    assert "read(study / 'development_labels.json')" not in source


def test_matched_runner_accounts_for_regenerated_native_continuation(tmp_path):
    from cxreason.path1.experiment_suite import digest
    from scripts.run_path1_dev120_refit_v1 import e1, matched, read, write, completed_case
    from scripts.score_path1_dev120_refit_v1 import audit_record
    base = inclusion_case('fixture', 'patient')
    case = PublicCase('cardiomegaly', base.dicom, base.patient_id, base.initial, base.turns)
    write(tmp_path / 'policy.json', {'test_fixture': True})
    def generate(c, turn, query, images, history, sample, sampled):
        generate.calls += 1
        request = {'task': c.task, 'dicom': c.dicom, 'key': turn.key, 'history': copy.deepcopy(history)}
        return {'request': request, 'request_sha256': digest(request), 'response': 'FINAL ANSWER: (b) Other',
                'input_tokens': 1, 'output_tokens': 1}
    generate.calls = 0
    provider = lambda c, turn, history: Evidence(public={}, expected=('a',) if turn.scorer_stage == 'bodypart' else None,
                                               available=True, source='synthetic_fixture')
    spec = {'arms': ['native'], 'matched_prefix': {'task': 'cardiomegaly', 'arms': ['native', 'selective_tool', 'tools_only']}}
    e1(tmp_path, spec, [case], {}, generate, provider)
    matched(tmp_path, spec, [case], generate, provider)
    for arm in spec['matched_prefix']['arms']:
        record = completed_case(tmp_path / 'matched_prefix' / arm, 'cases/cardiomegaly/fixture.json')
        assert record['incremental_calls'] == len(record['calls'])
        assert len(record['outputs']) == 3
        assert record['complete_suffix']
        if arm != 'native':
            assert record['incremental_calls'] == 2
            assert '(a)' in record['calls'][0]['request']['history'][-1]['response']
        audit_record(case, record)


def test_scoring_refuses_incomplete_generation_before_reading_references(tmp_path):
    from scripts.run_path1_dev120_refit_v1 import write
    from scripts.score_path1_dev120_refit_v1 import verify_bundle
    write(tmp_path / 'status.json', {'state': 'evaluation_arm_running_unscored'})
    with pytest.raises(RuntimeError, match='Generation incomplete'):
        verify_bundle(tmp_path, SPEC)
