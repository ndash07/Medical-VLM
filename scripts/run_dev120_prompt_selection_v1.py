"""Prepare a separate prompt follow-up; GPU commands require explicit invocation.

Development and evaluation generation never decode reference answers.
Selection is local after all three development candidates are sealed.
Evaluation scoring is local after all 904 selected-prompt outputs are sealed.
No original experiment source, policy, trajectory or manuscript is overwritten.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxreason.path1.dev120_refit import RefitEvidence
from cxreason.path1.evidence_prompt_selection_v1 import (
    CANDIDATES, INSTRUCTIONS, render_query, run_prompt_trace, select_candidate,
    validate_allocation, validate_development_labels, validate_reference_rows,
)
from cxreason.path1.experiment_suite import PublicCase, digest
from scripts import run_path1_dev120_refit_v1 as frozen
from scripts.score_path1_dev120_refit_v1 import audit_record, outcome, summarize, contrasts

STUDY = 'outputs/path1_dev120_prompt_selection_v1_20261012'
CONFIG = 'configs/path1_dev120_prompt_selection_v1.json'
PARENT = frozen.STUDY
SOURCES = (
    CONFIG, 'cxreason/path1/evidence_prompt_selection_v1.py',
    'scripts/run_dev120_prompt_selection_v1.py', 'scripts/launch_dev120_prompt_selection_v1.sh',
    'tests/test_dev120_prompt_selection_v1.py', 'docs/dev120_prompt_selection_v1.md',
)
PARENT_FILES = (
    'policy.json', 'policy_seal.json', 'protocol.json', 'partition.json',
    'development_public.json', 'development_labels.json', 'evaluation_public.json',
    'development_features.json', 'public_feature_seal.json', 'transfer.json',
    'runtime_lock.json', 'evaluation/native/seal.json',
)
GPU_SOURCE = 'scripts/medgemma_gpu_only_v3.py'
read, write, sha, verify_files = frozen.read, frozen.write, frozen.sha256_file, frozen.verify_files


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sealed_write(path, value):
    require(not path.exists(), 'Refusing to replace an existing sealed artifact')
    write(path, value)


def cases(parent, phase):
    return [PublicCase.from_dict(r) for r in read(parent / (phase + '_public.json'))]


def verify_parent(parent, spec):
    require(sha(parent / 'policy.json') == spec['parent_policy_sha256'], 'Parent policy changed')
    require(sha(parent / 'protocol.json') == spec['parent_protocol_sha256'], 'Parent protocol changed')
    verify_files(parent, read(parent / 'policy_seal.json')['files'])
    features = read(parent / 'public_feature_seal.json')
    verify_files(parent / 'public_features', features['features'])
    verify_files(parent / 'tool_inputs', features['mask_images'])
    verify_files(parent / 'evaluation/native', read(parent / 'evaluation/native/seal.json')['files'])
    validate_allocation(cases(parent, 'development'), cases(parent, 'evaluation'))
    partition = read(parent / 'partition.json')
    require(not {h for r in partition['development'] for h in r['image_sha256']}
            & {h for r in partition['evaluation'] for h in r['image_sha256']},
            'Original-image overlap')


def prepare(study, parent):
    require(not study.exists(), 'New follow-up directory already exists')
    spec = read(ROOT / CONFIG)
    require(tuple(spec['development_templates']) == CANDIDATES, 'Candidate list changed')
    verify_parent(parent, spec)
    inherited_sources = {name: value for name, value in read(parent / 'transfer.json')['files'].items()
                         if name.endswith('.py') and name.startswith(('cxreason/', 'scripts/'))}
    verify_files(ROOT, inherited_sources)
    parent_workspace = parent.parents[1]
    require(sha(ROOT / GPU_SOURCE) == sha(parent_workspace / GPU_SOURCE),
            'Inherited GPU-only implementation changed')
    development, evaluation = cases(parent, 'development'), cases(parent, 'evaluation')
    require(sum(len(c.turns) for c in development) == 550, 'Development workload changed')
    require(sum(len(c.turns) for c in evaluation) == 5226, 'Evaluation workload changed')
    protocol = {
        **spec, 'prepared_utc': frozen.now(), 'instructions': INSTRUCTIONS,
        'source_files': {name: sha(ROOT / name) for name in SOURCES},
        'inherited_sources': {**inherited_sources, GPU_SOURCE: sha(ROOT / GPU_SOURCE)},
        'parent_files': {name: sha(parent / name) for name in PARENT_FILES},
        'parent_study_relative': PARENT,
        'parent_generation_settings': read(parent / 'protocol.json')['generation'],
        'parent_seed': read(parent / 'protocol.json')['seed'],
    }
    write(study / 'protocol.json', protocol)
    write(study / 'protocol_seal.json', {'files': {'protocol.json': sha(study / 'protocol.json')},
                                       'frozen_before_followup_inference': True})
    write(study / 'preparation.json', {
        'state': 'prepared_not_launched', 'new_model_requests': 0,
        'development_cases': 120, 'development_candidates': 3,
        'fresh_shared_development_initial_calls': 120, 'development_suffix_calls': 1650,
        'evaluation_suffix_calls': 5226, 'evaluation_initial_calls_reused_from_parent': 904,
        'estimated_total_new_requests': 6996, 'evaluation_labels_transferred': False,
        'evaluation_label_values_read': False, 'original_artifacts_changed': False,
        'local_verified_parent': str(parent),
        'expected_spark_workspace': '/home/researcher/path1_dev120_gpu_v2_20261011/workspace',
        'state_transition': ['development_generation', 'local_development_selection',
                             'selected_prompt_evaluation', 'local_evaluation_scoring'],
    })
    frozen.status(study, 'prepared_not_launched', new_model_requests=0)


def verify_protocol(study, parent):
    verify_files(study, read(study / 'protocol_seal.json')['files'])
    spec = read(study / 'protocol.json')
    verify_files(ROOT, spec['source_files'])
    verify_files(ROOT, spec['inherited_sources'])
    verify_files(parent, spec['parent_files'])
    verify_parent(parent, spec)
    return spec


def inference_checks(study, parent):
    spec = verify_protocol(study, parent)
    require(not (parent / 'evaluation_labels.json').exists()
            and not (study / 'evaluation_labels.json').exists()
            and not (ROOT / PARENT / 'evaluation_labels.json').exists(),
            'Evaluation references present in inference workspace')
    # The inherited checks pin packages, source inputs, raw images and model weights.
    frozen.check_runtime(parent)
    verify_files(ROOT / 'model_snapshot', read(parent / 'transfer.json')['model_hashes'])
    return spec


class StoredFeatures:
    """Reuse only sealed public predictions, not answers or reference-selected panels."""
    def __init__(self, parent):
        self.parent = parent

    def __call__(self, case):
        value = read(self.parent / 'public_features' / case.task / (case.dicom + '.json'))
        require((value['task'], value['dicom'], value['patient_id'])
                == (case.task, case.dicom, case.patient_id), 'Public feature identity changed')
        return value

    def image_paths(self, case):
        feature = self(case)
        targets = (('Left_Lung', 'Right_Lung', 'Heart') if case.task == 'cardiomegaly'
                   else ('Left_Lung', 'Right_Lung', 'Left_Scapula', 'Right_Scapula')
                   if case.task == 'projection' else ('Left_Lung', 'Right_Lung'))
        # Exactly the paths/image ordering supplied by the parent evidence provider.
        return tuple(PARENT + '/tool_inputs/' + feature['source_image_sha256'] + '_' + t + '.png'
                     for t in targets)


def provider(parent):
    stored = StoredFeatures(parent)
    return RefitEvidence(read(parent / 'policy.json'), stored, stored.image_paths)


class GPUGenerator(frozen.Generator):
    def __init__(self, parent, study):
        super().__init__(read(parent / 'protocol.json'))
        self.study = study

    def __call__(self, *args, **kwargs):
        if self.session is None:
            from scripts.medgemma_gpu_only_v3 import GPUOnlyMedGemmaSession
            start = time.perf_counter()
            self.session = GPUOnlyMedGemmaSession(
                ROOT / 'model_snapshot', self.spec['generation']['image_size'],
                self.spec['generation']['max_new_tokens'])
            self.load_seconds = time.perf_counter() - start
            write(self.study / 'runtime/gpu_placement.json',
                  {'loaded_utc': frozen.now(), **self.session.placement})
        return super().__call__(*args, **kwargs)


def record_path(case):
    return 'cases/' + case.task + '/' + case.dicom + '.json'


def get_record(folder, case):
    value = frozen.completed_case(folder, record_path(case))
    require(value is not None, 'Missing sealed case record')
    return value


def seal_folder(folder, cohort, **fields):
    sealed_write(folder / 'seal.json', {'files': frozen.file_set(folder),
                                       'cases': len(cohort), 'sealed_utc': frozen.now(), **fields})


def verify_cohort_seal(folder, cohort):
    seal = read(folder / 'seal.json')
    require(seal['cases'] == len(cohort), 'Sealed case count changed')
    expected = {record_path(c) for c in cohort}
    actual = {p for p in seal['files'] if p.startswith('cases/') and not p.endswith('.sha256.json')}
    require(expected == actual, 'Sealed cohort membership changed')
    verify_files(folder, seal['files'])


def initial_prefix(case, call):
    return [{'key': 'init', 'question': case.initial.question,
             'images': list(case.initial.image_paths), 'response': call['response']}]


def develop(study, parent):
    spec = inference_checks(study, parent)
    require(not (study / 'selection.json').exists() and not (study / 'evaluation').exists(),
            'Development cannot restart after selection/evaluation')
    cohort = cases(parent, 'development')
    generate, evidence = GPUGenerator(parent, study), provider(parent)
    initials = study / 'development/initial'
    for case in cohort:
        if frozen.completed_case(initials, record_path(case)) is None:
            call = generate(case, case.initial, case.initial.question, case.initial.image_paths, [], 0, False)
            frozen.save_case(initials, record_path(case), {'initial_call': call,
                                                          'prefix': initial_prefix(case, call)})
    if not (initials / 'seal.json').exists():
        seal_folder(initials, cohort, shared_initials=True)
    verify_cohort_seal(initials, cohort)
    for candidate in CANDIDATES:
        folder = study / 'development' / candidate
        if (folder / 'seal.json').exists():
            verify_cohort_seal(folder, cohort)
            continue
        for index, case in enumerate(cohort):
            if frozen.completed_case(folder, record_path(case)) is None:
                initial = get_record(initials, case)
                record = run_prompt_trace(case=case, prefix=initial['prefix'], candidate=candidate,
                                          generate=generate, provider=evidence)
                record.update(initial_call=initial['initial_call'],
                              policy_sha256=spec['parent_policy_sha256'])
                frozen.save_case(folder, record_path(case), record)
            frozen.status(study, 'development_running_unscored', candidate=candidate,
                          completed_cases=index + 1, cases=120, new_requests_this_process=generate.calls)
        seal_folder(folder, cohort, candidate=candidate)
    all_seal = study / 'development/all_candidates_seal.json'
    if not all_seal.exists():
        sealed_write(all_seal, {'files': {name + '/seal.json': sha(study / 'development' / name / 'seal.json')
                                         for name in ('initial', *CANDIDATES)},
                               'all_candidates_complete_unscored': True})
    frozen.status(study, 'development_completed_unscored', candidates=3, cases=120,
                  new_requests_this_process=generate.calls)


def verify_development(study, parent):
    spec = verify_protocol(study, parent)
    seal = read(study / 'development/all_candidates_seal.json')
    require(seal['all_candidates_complete_unscored'], 'Development generation incomplete')
    require(set(seal['files']) == {name + '/seal.json' for name in ('initial', *CANDIDATES)},
            'Not all development candidates sealed')
    verify_files(study / 'development', seal['files'])
    cohort = cases(parent, 'development')
    for name in ('initial', *CANDIDATES):
        verify_cohort_seal(study / 'development' / name, cohort)
    return spec, cohort


def input_hashes(parent):
    values = read(parent / 'transfer.json')['files'].copy()
    values.update({PARENT + '/tool_inputs/' + name: value for name, value
                   in read(parent / 'public_feature_seal.json')['mask_images'].items()})
    return values


def audit_prompt_record(case, record, candidate, prefix, evidence, policy_sha,
                        generation=None, hashes=None):
    audit_record(case, record, prefix=prefix, policy_sha=policy_sha)
    require(record.get('candidate') == candidate and record['complete_suffix'],
            'Wrong candidate or incomplete prompt graph')
    require(len(record['calls']) == len(case.turns), 'Every suffix turn needs one fresh request')
    require(len(record['actions']) == len(case.turns), 'Every prompt turn needs an action record')
    require(record['arm'] == 'vlm_plus_evidence', 'Prompt arm identity changed')
    history = copy.deepcopy(prefix)
    for turn, output, call, action in zip(case.turns, record['outputs'], record['calls'], record['actions']):
        public = evidence(case, turn, copy.deepcopy(history))
        query = render_query(candidate, turn, public)
        require(call['request']['query'] == query and output['accepted_input']['question'] == query,
                'Prompt/public evidence changed')
        require(tuple(call['request']['images']) == turn.image_paths + public.images
                and tuple(output['accepted_input']['images']) == turn.image_paths + public.images,
                'Evidence image pool changed')
        require(action['evidence_sha256'] == digest(public.public)
                and action['action'] == 'EVIDENCE_CONDITIONED_GENERATE', 'Evidence/action changed')
        require(not call['request']['sampled'] and call['request']['sample'] == 0,
                'Generation sampling changed')
        if generation is not None:
            require(call['request']['settings'] == generation, 'Frozen generation settings changed')
            require(call['request']['sampling_seed'] is None, 'Deterministic request seed changed')
        if hashes is not None:
            paths = {p for r in history for p in r['images']} | set(turn.image_paths + public.images)
            require(set(call['request']['image_hashes']) == paths
                    and all(p in hashes and call['request']['image_hashes'][p] == hashes[p] for p in paths),
                    'Request image fingerprints changed')
        require(call['fresh_physical_request'] is True, 'Prompt suffix must not replay old responses')
        history.append(copy.deepcopy(output['accepted_input']))


def select(study, parent):
    require(not (study / 'selection.json').exists() and not (study / 'evaluation').exists(),
            'Selection is frozen once; no reselection after evaluation')
    spec, cohort = verify_development(study, parent)
    evidence, hashes = provider(parent), input_hashes(parent)
    records = {}
    # Complete all identity/history/prompt checks BEFORE decoding development references.
    for candidate in CANDIDATES:
        records[candidate] = []
        for case in cohort:
            initial = get_record(study / 'development/initial', case)
            record = get_record(study / 'development' / candidate, case)
            require(record['initial_call'] == initial['initial_call'], 'Common initial request changed')
            audit_prompt_record(case, record, candidate, initial['prefix'], evidence,
                                spec['parent_policy_sha256'], spec['parent_generation_settings'], hashes)
            records[candidate].append(record)
    labels = validate_development_labels(cohort, read(parent / 'development_labels.json'))
    outcomes = {}
    for candidate in CANDIDATES:
        values = [outcome(c, r, labels[(c.task, c.dicom)]) for c, r in zip(cohort, records[candidate])]
        outcomes[candidate] = [{**v, 'anatomy_correct': v['blocks'][1]} for v in values]
    winner, metrics = select_candidate(outcomes)
    selection = {'selected_candidate': winner, 'metrics': metrics, 'selected_utc': frozen.now(),
                 'protocol_sha256': sha(study / 'protocol.json'),
                 'development_output_seal_sha256': sha(study / 'development/all_candidates_seal.json'),
                 'policy_sha256': spec['parent_policy_sha256'],
                 'development_cases': len(cohort), 'evaluation_label_values_read': False,
                 'selection_uses_evaluation_results': False, 'prior_evaluation_results_inspected': True}
    sealed_write(study / 'selection.json', selection)
    sealed_write(study / 'selection_seal.json', {'files': {'selection.json': sha(study / 'selection.json')}})
    frozen.status(study, 'development_prompt_selected_not_evaluated', selected_candidate=winner)
    print(json.dumps({'selected_candidate': winner,
                      'selection_sha256': sha(study / 'selection.json')}), flush=True)


def verify_selection(study, parent, expected_sha):
    spec, _ = verify_development(study, parent)
    verify_files(study, read(study / 'selection_seal.json')['files'])
    require(expected_sha and sha(study / 'selection.json') == expected_sha,
            'Explicit locally approved selection SHA required')
    selected = read(study / 'selection.json')
    require(selected['protocol_sha256'] == sha(study / 'protocol.json')
            and selected['policy_sha256'] == spec['parent_policy_sha256']
            and selected['development_output_seal_sha256'] == sha(
                study / 'development/all_candidates_seal.json'), 'Selection lineage mismatch')
    require(selected['selected_candidate'] in CANDIDATES, 'Unknown selected candidate')
    return spec, selected


def evaluate(study, parent, selection_sha):
    inference_checks(study, parent)
    spec, selected = verify_selection(study, parent, selection_sha)
    cohort = cases(parent, 'evaluation')
    folder = study / 'evaluation'
    generate, evidence = GPUGenerator(parent, study), provider(parent)
    if (folder / 'seal.json').exists():
        verify_cohort_seal(folder, cohort)
        return
    for index, case in enumerate(cohort):
        if frozen.completed_case(folder, record_path(case)) is None:
            native = get_record(parent / 'evaluation/native', case)
            audit_record(case, native, policy_sha=spec['parent_policy_sha256'])
            record = run_prompt_trace(case=case, prefix=native['prefix'],
                                      candidate=selected['selected_candidate'], generate=generate,
                                      provider=evidence)
            record.update(initial_call=native['initial_call'], policy_sha256=spec['parent_policy_sha256'],
                          selection_sha256=selection_sha)
            frozen.save_case(folder, record_path(case), record)
        frozen.status(study, 'selected_prompt_evaluation_running_unscored',
                      completed_cases=index + 1, cases=904, new_requests_this_process=generate.calls)
    seal_folder(folder, cohort, selection_sha256=selection_sha)
    frozen.status(study, 'selected_prompt_evaluation_completed_unscored', cases=904)


def score_evaluation(study, parent, local_parent, selection_sha):
    require(not (study / 'scoring').exists(), 'Scoring destination already exists')
    spec, selected = verify_selection(study, parent, selection_sha)
    cohort = cases(parent, 'evaluation')
    verify_cohort_seal(study / 'evaluation', cohort)
    require(read(study / 'evaluation/seal.json')['selection_sha256'] == selection_sha,
            'Evaluation selection seal mismatch')
    evidence, records, hashes = provider(parent), [], input_hashes(parent)
    for case in cohort:
        record = get_record(study / 'evaluation', case)
        require(record['selection_sha256'] == selection_sha, 'Case selection hash changed')
        native = get_record(parent / 'evaluation/native', case)
        require(record['initial_call'] == native['initial_call'], 'Shared evaluation initial changed')
        audit_prompt_record(case, record, selected['selected_candidate'], native['prefix'],
                            evidence, spec['parent_policy_sha256'], spec['parent_generation_settings'], hashes)
        records.append(record)
    # This is the only evaluation-reference decoding in the new experiment.
    label_path = local_parent / 'evaluation_labels.json'
    require(sha(label_path) == read(parent / 'transfer.json')['evaluation_labels_sha256'],
            'Local evaluation references changed')
    labels = validate_reference_rows(cohort, read(label_path), 'evaluation')
    values = [outcome(c, r, labels[(c.task, c.dicom)]) for c, r in zip(cohort, records)]
    score_dir = study / 'scoring'
    previous = read(local_parent / 'scoring/provenance.json')
    for name in ('summary', 'outcomes'):
        require(sha(local_parent / 'scoring' / (name + '.json')) == previous[name + '_sha256'],
                'Original scored results changed')
    require(previous['policy_sha256'] == spec['parent_policy_sha256'],
            'Comparator controller changed')
    old = read(local_parent / 'scoring/outcomes.json')
    comparisons = {}
    for arm in spec['evaluation']['comparators']:
        prior_rows = old['arms'][arm] if 'arms' in old else old[arm]
        ordered = {(r['task'], r['dicom']): r for r in prior_rows}
        require(set(ordered) == {(c.task, c.dicom) for c in cohort}, 'Comparator cohort mismatch')
        comparisons[arm] = contrasts(cohort, [r['complete'] for r in values],
                                    [ordered[(c.task, c.dicom)]['complete'] for c in cohort],
                                    spec['evaluation']['bootstrap_seed'])
    report = {**summarize(values), 'candidate': selected['selected_candidate'],
              'selection_sha256': selection_sha, 'contrasts': comparisons,
              'new_suffix_calls': sum(len(r['calls']) for r in records),
              'standalone_logical_calls': len(cohort) + sum(len(r['calls']) for r in records),
              'standalone_logical_tokens': sum(sum(c['input_tokens'] + c['output_tokens']
                                                   for c in [r['initial_call'], *r['calls']])
                                             for r in records),
              'claim_scope': spec['claim_scope'], 'untouched_validation': False,
              'original_results_preserved': True}
    write(score_dir / 'summary.json', report)
    write(score_dir / 'outcomes.json', values)
    write(score_dir / 'seal.json', {'files': frozen.file_set(score_dir)})
    print(json.dumps({'state': 'selected_prompt_scored_locally',
                      'completed': report['completed'], 'cases': len(cohort)}), flush=True)


def export_setup(study):
    spec = read(study / 'protocol.json')
    verify_files(study, read(study / 'protocol_seal.json')['files'])
    verify_files(ROOT, spec['source_files'])
    target = study / 'setup.tar.gz'
    require(not target.exists(), 'Setup archive already exists')
    relative = study.resolve().relative_to(ROOT.resolve()).as_posix()
    files = list(SOURCES) + [relative + '/' + n for n in (
        'protocol.json', 'protocol_seal.json', 'preparation.json', 'status.json')]
    require(not any('evaluation_labels' in n for n in files), 'Evaluation labels in export')
    with tarfile.open(target, 'w:gz') as archive:
        for name in files:
            archive.add(ROOT / name, arcname=name, recursive=False)
    write(study / 'setup_archive_receipt.json', {'sha256': sha(target),
          'bytes': target.stat().st_size, 'files': files, 'contains_radiographs': False,
          'contains_evaluation_labels': False, 'new_model_requests': 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'export', 'develop', 'select', 'evaluate', 'score'))
    parser.add_argument('--study', type=Path, default=ROOT / STUDY)
    parser.add_argument('--parent-study', type=Path, default=ROOT / PARENT)
    parser.add_argument('--local-parent', type=Path, default=ROOT / PARENT)
    parser.add_argument('--selection-sha256')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.command in ('develop', 'evaluate'):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          TOKENIZERS_PARALLELISM='false')
    if args.command == 'prepare':
        prepare(args.study, args.parent_study)
    elif args.command == 'export':
        export_setup(args.study)
    elif args.command == 'develop':
        develop(args.study, args.parent_study)
    elif args.command == 'select':
        select(args.study, args.parent_study)
    elif args.command == 'evaluate':
        evaluate(args.study, args.parent_study, args.selection_sha256)
    else:
        score_evaluation(args.study, args.parent_study, args.local_parent, args.selection_sha256)


if __name__ == '__main__':
    main()
