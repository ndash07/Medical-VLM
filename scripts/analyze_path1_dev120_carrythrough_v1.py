"""Post-hoc first-failure analysis of sealed matched-prefix replies; no inference."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxreason.evaluation.choice_scorer import score_choice
from cxreason.path1.experiment_suite import PublicCase
from cxreason.path1.practical_verifiers import parse_mcq_options
from scripts.score_path1_dev120_refit_v1 import (
    ROOT, STUDY, audit_record, completed_case, read, require,
    sha256_file, verify_bundle,
)

PRIMARY_ARM = 'selective_tool'
TASK = 'cardiomegaly'
OUTPUT = ROOT / 'outputs/path1_dev120_carrythrough_v1_20261012'
CATEGORIES = ('later_anatomy', 'measurement', 'decision', 'missing_reply',
              'unparsed_or_illegal_reply', 'successful_continuation')


def observations(turns, record, answers):
    replies = {entry['key']: entry['response'] for entry in record['outputs']}
    observed = []
    for turn in turns:
        response = replies.get(turn.key, '')
        scored = score_choice(stage=turn.scorer_stage, question=turn.question,
                              answer=answers[turn.key], response=response)
        if not response.strip():
            status = 'missing_reply'
        elif not scored.selected or not set(scored.selected) <= set(parse_mcq_options(turn.question)):
            status = 'unparsed_or_illegal_reply'
        else:
            status = 'scored_selection'
        observed.append({'key': turn.key, 'stage': turn.scorer_stage,
                         'score': scored.score, 'status': status, 'parser_method': scored.method})
    return observed


def classify(corrected, observed, complete_suffix):
    """One mutually exclusive earliest-failure category per corrected target."""
    require(bool(observed), 'Missing target stage')
    if not corrected:
        return None
    require(observed[0]['score'] == 1, 'Corrected target is not scored correct')
    for turn in observed[1:]:
        if turn['score'] == 1:
            continue
        category = turn['status'] if turn['status'] != 'scored_selection' else {
            'bodypart': 'later_anatomy', 'measurement': 'measurement', 'final': 'decision',
        }.get(turn['stage'])
        require(category in CATEGORIES[:-1], 'Unexpected downstream failure stage')
        return {'category': category, 'key': turn['key'], 'stage': turn['stage'],
                'response_status': turn['status']}
    require(complete_suffix, 'All turns correct but generation graph marked incomplete')
    return {'category': 'successful_continuation', 'key': None, 'stage': None, 'response_status': None}


def summarize(rows):
    corrected = [row for row in rows if row['corrected_target']]
    failures = Counter(row['first_failure']['category'] for row in corrected)
    require(sum(failures.values()) == len(corrected), 'Failure partition does not cover corrected targets')
    next_stages = defaultdict(lambda: {'corrected_targets': 0, 'next_turn_correct': 0})
    for row in corrected:
        if row['next_stage'] is not None:
            bucket = next_stages[row['next_stage']]
            bucket['corrected_targets'] += 1
            bucket['next_turn_correct'] += row['next_turn_correct']
    successes = failures['successful_continuation']
    denominator = len(corrected)
    require(successes == sum(row['continuation_correct'] for row in corrected), 'Carry-through numerator mismatch')
    return {
        'cases': len(rows), 'patients': len({r['patient_id'] for r in rows}),
        'target_correct': sum(row['target_correct'] for row in rows),
        'target_through_final_correct': sum(row['continuation_correct'] for row in rows),
        'full_chain_complete': sum(row['full_chain_correct'] for row in rows),
        'corrected_targets': denominator,
        'corrected_target_patients': len({r['patient_id'] for r in corrected}),
        'first_failure_counts': {category: failures[category] for category in CATEGORIES},
        'conditional_next_turn_correct': sum(row['next_turn_correct'] for row in corrected),
        'conditional_next_turn_by_stage': dict(next_stages),
        'carrythrough_successes': successes,
        'carrythrough_percent': 100 * successes / denominator if denominator else None,
        'conditional_denominator': 'native target score != 1 and intervention target score == 1',
    }


def write_new(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def analyze(destination=OUTPUT):
    local = ROOT / STUDY
    provenance = read(local / 'scoring/provenance.json')
    study = ROOT / provenance['retrieved_study']
    spec = read(local / 'protocol.json')
    original = read(local / 'scoring/summary.json')
    for name in ('summary', 'outcomes'):
        require(sha256_file(local / 'scoring' / (name + '.json')) == provenance[name + '_sha256'], 'Scoring output drift')
    require(sha256_file(ROOT / provenance['scorer']) == provenance['scorer_sha256'], 'Frozen scorer drift')
    require(sha256_file(study / 'policy.json') == provenance['policy_sha256'], 'Frozen policy drift')
    require(sha256_file(study / 'protocol.json') == provenance['protocol_sha256'], 'Frozen protocol drift')
    verify_bundle(study, spec)
    locks = read(local / 'transfer.json')
    require(sha256_file(local / 'evaluation_labels.json') == locks['evaluation_labels_sha256'], 'Local references drift')
    require(sha256_file(study / 'evaluation_public.json') == sha256_file(local / 'evaluation_public.json'), 'Cohort drift')
    # All reference access is local and AFTER checking the completed output seals.
    cases = [PublicCase.from_dict(c) for c in read(local / 'evaluation_public.json') if c['task'] == TASK]
    answers = {(r['task'], r['dicom']): r['answers'] for r in read(local / 'evaluation_labels.json')}
    rows, arms, identities = {}, {}, {}
    input_seals = {'policy_seal.json': sha256_file(study / 'policy_seal.json')}
    for arm in spec['matched_prefix']['arms']:
        arm_rows = []
        for case in cases:
            relative = 'cases/' + case.task + '/' + case.dicom + '.json'
            native = completed_case(study / 'evaluation/native', relative)
            branch = completed_case(study / 'matched_prefix' / arm, relative)
            require(native is not None and branch is not None, 'Missing sealed input case')
            target = next(i for i, turn in enumerate(case.turns) if turn.scorer_stage == 'bodypart')
            suffix = case.turns[target:]
            prefix = native['prefix'] + [output['accepted_input'] for output in native['outputs'][:target]]
            audit_record(case, branch, prefix=prefix, turns=suffix, policy_sha=provenance['policy_sha256'])
            label = answers[(case.task, case.dicom)]
            native_observed = observations(case.turns, native, label)
            observed = observations(suffix, branch, label)
            corrected = native_observed[target]['score'] != 1 and observed[0]['score'] == 1
            failure = classify(corrected, observed, branch['complete_suffix'])
            continuation = branch['complete_suffix'] and all(turn['score'] == 1 for turn in observed)
            full_chain = continuation and all(turn['score'] == 1 for turn in native_observed[:target])
            if arm == PRIMARY_ARM and corrected:
                require(branch['actions'][0]['action'] == 'DIRECT_SELECT', 'Primary corrected target was not directly selected')
            arm_rows.append({
                'task': case.task, 'dicom': case.dicom, 'patient_id': case.patient_id,
                'native_target_score': native_observed[target]['score'],
                'target_score': observed[0]['score'], 'target_correct': observed[0]['score'] == 1,
                'corrected_target': corrected, 'first_failure': failure,
                'next_stage': observed[1]['stage'] if len(observed) > 1 else None,
                'next_turn_correct': len(observed) > 1 and observed[1]['score'] == 1,
                'continuation_correct': continuation, 'full_chain_correct': full_chain,
                'observed_turns': observed,
            })
        summary = summarize(arm_rows)
        require({k: summary[k] for k in ('cases', 'target_correct', 'target_through_final_correct', 'full_chain_complete')}
                == original['matched_prefix'][arm], 'Original matched-prefix scores not reproduced')
        arms[arm], rows[arm] = summary, arm_rows
        identities[arm] = {r['dicom'] for r in arm_rows if r['corrected_target']}
        relative = 'matched_prefix/' + arm + '/seal.json'
        input_seals[relative] = sha256_file(study / relative)
    primary = arms[PRIMARY_ARM]
    tool_arms = ('tools_only', 'always_tool', 'selective_tool')
    same_corrected = all(identities[arm] == identities[PRIMARY_ARM] for arm in tool_arms)
    same_categories = all(arms[arm]['first_failure_counts'] == primary['first_failure_counts'] for arm in tool_arms)
    report = {
        'status': 'sealed_matched_prefix_posthoc_analysis_completed',
        'completed_utc': datetime.now(timezone.utc).isoformat(), 'primary_arm': PRIMARY_ARM,
        'task': TASK, 'analysis_is_posthoc': True, 'new_model_requests': 0,
        'existing_matched_prefix_summary_reproduced_for_all_six_arms': True,
        'primary': primary, 'arms': arms,
        'tool_arms_have_same_corrected_case_set': same_corrected,
        'tool_arms_have_same_first_failure_counts': same_categories,
        'tool_arms_pooled_as_independent_replications': False,
        'interpretation': 'earliest benchmark-noncorrect downstream reply; descriptive location, not clinical mechanism or causal efficacy',
        'failure_order': 'chronological after the target; missing/unparsed/illegal replies distinguished from noncorrect legal selections',
        'percentage_uncertainty': 'descriptive fraction; no inferential claim or independent-validation claim',
        'source_study': provenance['retrieved_study'], 'source_policy_sha256': provenance['policy_sha256'],
        'source_protocol_sha256': provenance['protocol_sha256'], 'source_summary_sha256': provenance['summary_sha256'],
        'source_labels_sha256': locks['evaluation_labels_sha256'], 'input_seals': input_seals,
        'analysis_source_sha256': sha256_file(Path(__file__)),
        'prior_design_exposure_remains': True, 'clinical_validation': False,
    }
    destination.mkdir(parents=True, exist_ok=False)
    write_new(destination / 'summary.json', report)
    write_new(destination / 'case_outcomes.json', rows)
    write_new(destination / 'seal.json', {'files': {name: sha256_file(destination / name)
                                                for name in ('summary.json', 'case_outcomes.json')},
                                         'analysis_source_sha256': report['analysis_source_sha256']})
    print(json.dumps({'status': report['status'], 'primary': primary,
                      'same_corrected_cases': same_corrected, 'same_failure_counts': same_categories,
                      'new_model_requests': 0}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    analyze(parser.parse_args().output_dir.resolve())
