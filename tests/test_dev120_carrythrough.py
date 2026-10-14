"""Carry-through conditions and first-failure categories must not double count."""
import pytest
from types import SimpleNamespace

from scripts.analyze_path1_dev120_carrythrough_v1 import classify, observations, summarize


def turn(key, stage):
    return SimpleNamespace(key=key, scorer_stage=stage, question='Choose (a) Correct (b) Wrong')


def observed(stage, score=1, status='scored_selection'):
    return {'key': stage, 'stage': stage, 'score': score, 'status': status}


def test_first_error_wins_even_if_later_stages_also_fail():
    result = classify(True, [observed('bodypart'), observed('bodypart', 0),
                             observed('measurement', 0), observed('final', 0)], True)
    assert result['category'] == 'later_anatomy'


@pytest.mark.parametrize('stage,category', [('measurement', 'measurement'), ('final', 'decision')])
def test_failure_stage(stage, category):
    assert classify(True, [observed('bodypart'), observed(stage, 0)], True)['category'] == category


@pytest.mark.parametrize('status', ['missing_reply', 'unparsed_or_illegal_reply'])
def test_missing_and_unparsed_failures_remain_distinct(status):
    assert classify(True, [observed('bodypart'), observed('measurement', 0, status)], False)['category'] == status


def test_success_requires_entire_complete_suffix():
    result = classify(True, [observed('bodypart'), observed('measurement'), observed('final')], True)
    assert result['category'] == 'successful_continuation'
    with pytest.raises(RuntimeError, match='marked incomplete'):
        classify(True, [observed('bodypart'), observed('final')], False)


def test_not_corrected_does_not_enter_conditional_denominator():
    assert classify(False, [observed('bodypart', 0), observed('final', 0)], True) is None
    with pytest.raises(RuntimeError, match='not scored correct'):
        classify(True, [observed('bodypart', 0)], True)


def test_response_extraction_distinguishes_missing_unparsed_illegal_and_wrong():
    turns = tuple(turn(str(i), 'measurement') for i in range(4))
    record = {'outputs': [{'key': '1', 'response': 'No usable selection'},
                          {'key': '2', 'response': 'FINAL ANSWER: (h)'},
                          {'key': '3', 'response': 'FINAL ANSWER: (b) Wrong'}]}
    result = observations(turns, record, {t.key: '(a) Correct' for t in turns})
    assert [r['status'] for r in result] == ['missing_reply', 'unparsed_or_illegal_reply',
                                           'unparsed_or_illegal_reply', 'scored_selection']


def row(corrected, success, category, patient):
    return {'corrected_target': corrected, 'target_correct': corrected,
            'first_failure': {'category': category} if corrected else None,
            'next_stage': 'measurement', 'next_turn_correct': success,
            'continuation_correct': success, 'full_chain_correct': success, 'patient_id': patient}


def test_conditional_denominator_excludes_uncorrected_cases():
    rows = [row(True, True, 'successful_continuation', 'p1'),
            row(True, False, 'measurement', 'p2'), row(False, False, None, 'p3')]
    result = summarize(rows)
    assert result['cases'] == 3 and result['corrected_targets'] == 2
    assert result['carrythrough_percent'] == 50
    assert sum(result['first_failure_counts'].values()) == 2


def test_zero_corrected_denominator_is_undefined_not_zero_percent():
    result = summarize([row(False, False, None, 'p1')])
    assert result['carrythrough_percent'] is None
    assert result['carrythrough_successes'] == 0


def test_sealed_actual_analysis_reproduces_original_counts_without_pooling():
    from scripts.render_dev120_carrythrough_rows_v1 import load
    report, _ = load()
    primary = report['primary']
    assert primary['cases'] == primary['patients'] == 75
    assert primary['corrected_targets'] == primary['corrected_target_patients'] == 58
    assert primary['carrythrough_successes'] == 2
    assert primary['first_failure_counts'] == {
        'later_anatomy': 39, 'measurement': 13, 'decision': 3,
        'missing_reply': 0, 'unparsed_or_illegal_reply': 1, 'successful_continuation': 2}
    assert sum(primary['first_failure_counts'].values()) == 58
    assert primary['carrythrough_percent'] == pytest.approx(100 * 2 / 58)
    assert report['new_model_requests'] == 0
    assert not report['tool_arms_pooled_as_independent_replications']
    assert report['existing_matched_prefix_summary_reproduced_for_all_six_arms']
    assert report['tool_arms_have_same_corrected_case_set']
    assert report['tool_arms_have_same_first_failure_counts']


def test_paper_embedded_posthoc_rows_match_sealed_analysis():
    from scripts.render_dev120_carrythrough_rows_v1 import render, ROOT
    paper = (ROOT / 'wacv-2027-author-kit-template/alternative.tex').read_text(encoding='utf-8')
    assert render() in paper
    # Guard the scientific interpretation, using the current concise wording.
    # Exact archived prose ("not a new validated metric") is not required.
    for phrase in ('Post-hoc carry-through analysis', 'Where corrected targets first fail',
                   'post-hoc conditional proportion', 'unconditional results retain all 75 cases',
                   'not independent replications'):
        assert phrase in paper
    assert r'$2/58=3.4\%$' in paper
    assert 'unconditional continuation success remains $2/75$' in paper
