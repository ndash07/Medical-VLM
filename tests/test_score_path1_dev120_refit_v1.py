import copy
from types import SimpleNamespace

import pytest

from cxreason.path1.experiment_suite import PublicStage, digest
from scripts.score_path1_dev120_refit_v1 import audit_record, contrasts, outcome, summarize


def fixture():
    stages = [('criteria', 'criteria'), ('custom_criteria', 'custom_criteria'),
              ('bodypart_0', 'bodypart'), ('bodypart_1', 'bodypart'),
              ('measurement', 'measurement'), ('final', 'final')]
    turns = tuple(PublicStage(key, stage, 'Choose (a) Correct (b) Wrong', ('image.png',))
                  for key, stage in stages)
    case = SimpleNamespace(task='test', dicom='synthetic', patient_id='patient', turns=turns)
    prefix = [{'key': 'init', 'question': 'Initial diagnosis', 'images': ['image.png'],
               'response': 'FINAL ANSWER: (b) Wrong'}]
    history, outputs = copy.deepcopy(prefix), []
    for turn in turns:
        accepted = {'key': turn.key, 'question': turn.question, 'images': list(turn.image_paths),
                    'response': 'FINAL ANSWER: (a) Correct'}
        outputs.append({'key': turn.key, 'parent_sha256': digest(history),
                        'accepted_input': accepted, 'response': accepted['response']})
        history.append(copy.deepcopy(accepted))
    record = {'task': case.task, 'dicom': case.dicom, 'label_access_during_execution': False,
              'policy_sha256': 'fixed', 'prefix': prefix, 'outputs': outputs,
              'complete_suffix': True, 'incremental_calls': 0, 'calls': []}
    return case, record, {t.key: '(a) Correct' for t in turns}


def test_completion_excludes_initial_diagnosis():
    case, record, answers = fixture()
    result = outcome(case, record, answers)
    assert result['complete'] and result['blocks'] == [True] * 4
    assert result['prefix_depth'] == 4


@pytest.mark.parametrize('key, block, depth', [('custom_criteria', 0, 0),
                                             ('bodypart_1', 1, 1),
                                             ('measurement', 2, 2), ('final', 3, 3)])
def test_every_refinement_and_repeated_anatomy_turn_counts(key, block, depth):
    case, record, answers = fixture()
    next(r for r in record['outputs'] if r['key'] == key)['response'] = 'FINAL ANSWER: (b) Wrong'
    result = outcome(case, record, answers)
    assert not result['complete'] and not result['blocks'][block]
    assert result['prefix_depth'] == depth


def test_missing_continuation_gets_no_completion_credit():
    case, record, answers = fixture()
    record['outputs'] = record['outputs'][:3]
    record['complete_suffix'] = False
    result = outcome(case, record, answers)
    assert not result['complete'] and not result['graph_complete']
    assert result['blocks'] == [True, False, False, False]


def test_summary_uses_task_macro_not_pooled_percentage():
    rows = [{'task': 'one', 'complete': True, 'graph_complete': True, 'blocks': [True] * 4,
             'prefix_depth': 4}] + [
        {'task': 'two', 'complete': False, 'graph_complete': True, 'blocks': [False] * 4,
         'prefix_depth': 0} for _ in range(3)]
    result = summarize(rows)
    assert result['cases'] == 4 and result['completed'] == 1
    assert result['task_macro_completion_percent'] == 50


def test_audit_rejects_wrong_prefix_and_stale_regeneration():
    case, record, _ = fixture()
    audit_record(case, record, prefix=record['prefix'], policy_sha='fixed')
    with pytest.raises(RuntimeError, match='Common prefix'):
        audit_record(case, record, prefix=[])
    record['outputs'][1]['parent_sha256'] = 'stale'
    with pytest.raises(RuntimeError, match='Stale suffix'):
        audit_record(case, record)


def test_audit_rejects_label_access_flag():
    case, record, _ = fixture()
    record['label_access_during_execution'] = True
    with pytest.raises(RuntimeError, match='label access'):
        audit_record(case, record)


def test_paired_contrast_zero_when_outcomes_match_across_shared_patients():
    cases = [SimpleNamespace(task=task, patient_id=patient)
             for task in ('one', 'two') for patient in ('p1', 'p2')]
    results = [True, False, False, True]
    result = contrasts(cases, results, results, seed=20261010)
    assert result['task_macro_difference_pp'] == 0
    assert result['patient_cluster_interval95_pp'] == [0, 0]
    assert result['gains'] == result['losses'] == 0
