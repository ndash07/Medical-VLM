"""Local-only scoring after the COMPLETE Spark output bundle is sealed.

No paper edits. No scoring or reference-dependent routing on the Spark.
The old benchmark exposure remains part of the interpretation.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxreason.evaluation.choice_scorer import score_choice
from cxreason.path1.experiment_suite import PublicCase, digest
from cxreason.vision.chestx_det import sha256_file
from scripts.run_path1_dev120_refit_v1 import STUDY, read, write, verify_files, completed_case


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_bundle(study, spec):
    """Must finish BEFORE evaluation references are opened."""
    require(read(study / 'status.json')['state'] == 'queued_generation_completed_unscored', 'Generation incomplete')
    verify_files(study, read(study / 'policy_seal.json')['files'])
    verify_files(study / 'evaluation', read(study / 'evaluation/all_arms_seal.json')['files'])
    for arm in spec['arms']:
        folder = study / 'evaluation' / arm
        verify_files(folder, read(folder / 'seal.json')['files'])
    for ceiling in spec['budget']['ceilings_per_task']:
        for arm in spec['budget']['arms']:
            folder = study / 'budgets' / (arm + '_' + str(ceiling))
            verify_files(folder, read(folder / 'seal.json')['files'])
    for arm in spec['matched_prefix']['arms']:
        folder = study / 'matched_prefix' / arm
        verify_files(folder, read(folder / 'seal.json')['files'])
    features = read(study / 'public_feature_seal.json')
    verify_files(study / 'public_features', features['features'])
    verify_files(study / 'tool_inputs', features['mask_images'])


def audit_record(case, record, *, prefix=None, turns=None, policy_sha=None):
    turns = case.turns if turns is None else turns
    require((record['task'], record['dicom']) == (case.task, case.dicom), 'Case mismatch')
    require(record['label_access_during_execution'] is False, 'Execution label access flag')
    if policy_sha is not None:
        require(record['policy_sha256'] == policy_sha, 'Policy hash mismatch')
    if prefix is not None:
        require(record['prefix'] == prefix, 'Common prefix mismatch')
    require(len(record['outputs']) <= len(turns), 'Extra output turns')
    require(record['complete_suffix'] == (len(record['outputs']) == len(turns)), 'Inconsistent graph completion')
    history, parents = copy.deepcopy(record['prefix']), {}
    for turn, output in zip(turns, record['outputs']):
        require(output['key'] == turn.key, 'Stage order mismatch')
        require(output['parent_sha256'] == digest(history), 'Stale suffix history')
        accepted = output['accepted_input']
        require(accepted['key'] == turn.key and accepted['response'] == output['response'], 'Accepted answer mismatch')
        require(accepted.get('stage_question', accepted['question']) == turn.question, 'Question mismatch')
        require(tuple(accepted.get('stage_images', accepted['images'])) == turn.image_paths, 'Displayed input mismatch')
        parents[turn.key] = copy.deepcopy(history)
        history.append(copy.deepcopy(accepted))
    require(record['incremental_calls'] == len(record['calls']), 'Physical call accounting mismatch')
    for call in record['calls']:
        request = call['request']
        require(call['request_sha256'] == digest(request), 'Request digest mismatch')
        require((request['task'], request['dicom']) == (case.task, case.dicom), 'Request identity mismatch')
        if request['key'] in parents:
            require(request['history'] == parents[request['key']], 'Request used wrong preceding context')


def outcome(case, record, answers, turns=None):
    turns = case.turns if turns is None else turns
    responses = {r['key']: r['response'] for r in record['outputs']}
    scores = {t.key: score_choice(stage=t.scorer_stage, question=t.question,
                                 answer=answers[t.key], response=responses.get(t.key, '')).score for t in turns}
    blocks = []
    for name, stages in (('criterion', {'criteria', 'custom_criteria'}), ('anatomy', {'bodypart'}),
                         ('measurement', {'measurement'}), ('decision', {'final'})):
        selected = [t for t in turns if t.scorer_stage in stages]
        blocks.append(bool(selected) and all(scores[t.key] == 1 for t in selected))
    return {'task': case.task, 'dicom': case.dicom, 'patient_id': case.patient_id,
            'complete': record['complete_suffix'] and all(v == 1 for v in scores.values()),
            'graph_complete': record['complete_suffix'], 'stage_scores': scores, 'blocks': blocks,
            'prefix_depth': next((i for i, good in enumerate(blocks) if not good), 4)}


def summarize(rows):
    result = {}
    for task in sorted({r['task'] for r in rows}):
        subset = [r for r in rows if r['task'] == task]
        result[task] = {'cases': len(subset), 'completed': sum(r['complete'] for r in subset),
                        'incomplete_graphs': sum(not r['graph_complete'] for r in subset),
                        'block_correct': [sum(r['blocks'][i] for r in subset) for i in range(4)],
                        'mean_depth': sum(r['prefix_depth'] for r in subset) / len(subset)}
    return {'cases': len(rows), 'completed': sum(r['complete'] for r in rows), 'by_task': result,
            'task_macro_completion_percent': 100 * sum(r['completed'] / r['cases'] for r in result.values()) / len(result)}


def contrasts(cases, a, b, seed):
    import numpy as np
    patients = sorted({c.patient_id for c in cases})
    indices = {p: i for i, p in enumerate(patients)}
    weights = np.random.default_rng(seed).multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=10000)
    diffs, raw = [], []
    for task in sorted({c.task for c in cases}):
        denominator, numerator = np.zeros(len(patients)), np.zeros(len(patients))
        for case, selected, other in zip(cases, a, b):
            if case.task == task:
                denominator[indices[case.patient_id]] += 1
                numerator[indices[case.patient_id]] += int(selected) - int(other)
        den = weights @ denominator
        diffs.append(np.divide(weights @ numerator, den, out=np.full(len(den), np.nan), where=den != 0))
        raw.append(float(numerator.sum() / denominator.sum()))
    values = 100 * np.mean(diffs, axis=0)
    return {'task_macro_difference_pp': 100 * float(np.mean(raw)),
            'patient_cluster_interval95_pp': np.quantile(values[np.isfinite(values)], [.025, .975]).tolist(),
            'gains': sum(x and not y for x, y in zip(a, b)), 'losses': sum(y and not x for x, y in zip(a, b)),
            'boundary': 'sampling uncertainty only; not a correction for historical design exposure'}


def score(retrieved):
    local = ROOT / STUDY
    locks = read(local / 'transfer.json')
    spec = read(local / 'protocol.json')
    require(sha256_file(retrieved / 'protocol.json') == sha256_file(local / 'protocol.json'), 'Protocol mismatch')
    require(sha256_file(retrieved / 'transfer.json') == sha256_file(local / 'transfer.json'), 'Transfer mismatch')
    verify_bundle(retrieved, spec)
    require(sha256_file(local / 'evaluation_labels.json') == locks['evaluation_labels_sha256'], 'Local labels drifted')
    require(sha256_file(retrieved / 'evaluation_public.json') == sha256_file(local / 'evaluation_public.json'), 'Cohort mismatch')
    cases = [PublicCase.from_dict(r) for r in read(local / 'evaluation_public.json')]
    labels = {(r['task'], r['dicom']): r['answers'] for r in read(local / 'evaluation_labels.json')}
    require(set(labels) == {(c.task, c.dicom) for c in cases}, 'Label set mismatch')
    policy_sha = sha256_file(retrieved / 'policy.json')
    outcomes, summaries, native_records = {}, {}, {}
    for arm in spec['arms']:
        rows, logical = [], []
        for case in cases:
            key = (case.task, case.dicom)
            record = completed_case(retrieved / 'evaluation' / arm, 'cases/' + case.task + '/' + case.dicom + '.json')
            require(record is not None, 'Missing sealed case')
            if arm == 'native':
                native_records[key] = record
            native = native_records[key]
            audit_record(case, record, prefix=native['prefix'], policy_sha=policy_sha)
            calls = [record['initial_call'], *record['calls']]
            for action in record['actions']:
                if action.get('shared_native_replay'):
                    matches = [c for c in native['calls'] if c['request']['key'] == action['key']]
                    require(len(matches) == 1, 'Missing shared native call')
                    calls.extend(matches)
            logical.extend(calls)
            rows.append(outcome(case, record, labels[key]))
        outcomes[arm] = rows
        summaries[arm] = {**summarize(rows), 'standalone_logical_calls': len(logical),
                          'logical_input_tokens': sum(c['input_tokens'] for c in logical),
                          'logical_output_tokens': sum(c['output_tokens'] for c in logical)}
    paired = {arm: contrasts(cases, [r['complete'] for r in outcomes['selective_tool']],
                           [r['complete'] for r in outcomes[arm]], spec['seed']) for arm in spec['arms'][:-1]}
    budget_summary = {}
    selected = [c for c in cases if c.task in spec['budget']['tasks']]
    for ceiling in spec['budget']['ceilings_per_task']:
        for arm in spec['budget']['arms']:
            name = arm + '_' + str(ceiling)
            folder = retrieved / 'budgets' / name
            rows, spent = [], Counter()
            for case in selected:
                record = completed_case(folder, 'cases/' + case.task + '/' + case.dicom + '.json')
                require(record is not None, 'Missing budget record')
                audit_record(case, record, prefix=native_records[(case.task, case.dicom)]['prefix'], policy_sha=policy_sha)
                rows.append(outcome(case, record, labels[(case.task, case.dicom)]))
                spent[case.task] += record['incremental_calls']
            require(dict(spent) == read(folder / 'seal.json')['spent_by_task'], 'Budget spent mismatch')
            require(all(v <= ceiling for v in spent.values()), 'Budget exceeded')
            budget_summary[name] = {**summarize(rows), 'additional_physical_calls_by_task': dict(spent)}
    matched_summary = {}
    selected = [c for c in cases if c.task == spec['matched_prefix']['task']]
    for arm in spec['matched_prefix']['arms']:
        rows, targets = [], 0
        for case in selected:
            record = completed_case(retrieved / 'matched_prefix' / arm, 'cases/' + case.task + '/' + case.dicom + '.json')
            require(record is not None, 'Missing matched-prefix record')
            target_index = next(i for i, t in enumerate(case.turns) if t.scorer_stage == 'bodypart')
            native = native_records[(case.task, case.dicom)]
            prefix = native['prefix'] + [r['accepted_input'] for r in native['outputs'][:target_index]]
            audit_record(case, record, prefix=prefix, turns=case.turns[target_index:], policy_sha=policy_sha)
            row = outcome(case, record, labels[(case.task, case.dicom)], turns=case.turns[target_index:])
            targets += row['stage_scores'][case.turns[target_index].key] == 1
            earlier = outcome(case, native, labels[(case.task, case.dicom)], turns=case.turns)['stage_scores']
            row['full_chain_complete'] = row['complete'] and all(earlier[t.key] == 1 for t in case.turns[:target_index])
            rows.append(row)
        matched_summary[arm] = {'cases': len(rows), 'target_correct': targets,
                               'target_through_final_correct': sum(r['complete'] for r in rows),
                               'full_chain_complete': sum(r['full_chain_complete'] for r in rows)}
    destination = local / 'scoring'
    require(not destination.exists(), 'Refusing to overwrite prior scoring report')
    write(destination / 'outcomes.json', outcomes)
    write(destination / 'summary.json', {'status': 'sealed_outputs_locally_scored', 'prior_design_exposure_remains': True,
          'untouched_validation': False, 'arms': summaries, 'selective_contrasts': paired,
          'budget_runs': budget_summary, 'matched_prefix': matched_summary,
          'timing_and_external_not_in_this_report': True, 'policy_sha256': policy_sha})
    print(json.dumps({'status': 'sealed_outputs_locally_scored', 'cases_per_arm': len(cases), 'paper_modified': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieved-study', type=Path, required=True)
    score(parser.parse_args().retrieved_study.resolve())
