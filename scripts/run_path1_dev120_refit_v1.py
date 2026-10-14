"""Versioned development-only refit and fresh, label-blind Spark evaluation.

construct/export run locally. Spark receives development labels ONLY; the
evaluation label file stays local. No old outputs, fitted policies or response
caches are accepted as inputs. Existing feature definitions remain disclosed.
"""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
import re
import sys
import tarfile
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cxreason.data.cxreasonbench import CXReasonBenchPath1Loader, PATH1_TASKS
from cxreason.path1.dev120_refit import RefitEvidence, feature_record, fit_policy, partition
from cxreason.path1.evidence_controls import CallBudget
from cxreason.path1.experiment_suite import Evidence, PublicCase, PublicStage, digest, run_trace
from cxreason.vision.chestx_det import CHESTX_DET_TARGETS, ChestXDetSegmenter, sha256_file

STUDY = 'outputs/path1_dev120_refit_v1_20261010'
CONFIG = 'configs/path1_dev120_refit_v1.json'
SOURCE = 'scripts/run_path1_dev120_refit_v1.py'
MODEL_FINGERPRINT = 'outputs/path1_spark_results_audit_v1/retrieved/outputs/path1_supported_evidence_comparison_v4_spark_fixed_init/locks.json'
PACKAGES = ('torch', 'torchvision', 'transformers', 'tokenizers', 'huggingface-hub', 'safetensors', 'Pillow', 'numpy', 'scipy', 'scikit-learn', 'accelerate', 'torchxrayvision')


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def status(study, state, **fields):
    write(study / 'status.json', {'state': state, 'updated_utc': now(), **fields})
    print(json.dumps({'state': state, **fields}), flush=True)


def file_set(folder):
    return {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'seal.json' and not p.name.endswith('.tmp')}


def verify_files(folder, files):
    for relative, expected in files.items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder.resolve()) or sha256_file(path) != expected:
            raise RuntimeError('Sealed file absent or drifted: ' + relative)


def construct(study):
    if study.exists():
        raise RuntimeError('New study directory already exists; refusing replacement')
    spec = read(ROOT / CONFIG)
    benchmark = ROOT / 'physionet.org/files/chexstruct-cxreasonbench/1.0.1/CXReasonBench'
    images = ROOT / 'physionet.org/files/mimic-cxr-jpg/2.1.0/files'
    loader = CXReasonBenchPath1Loader(benchmark, images)
    rows, public, labels, image_hashes, qa_hashes = [], {}, {}, {}, {}
    for task in PATH1_TASKS:
        if len(loader.case_ids(task)) != 100:
            raise RuntimeError('Expected original 100-case task index')
        for index, dicom in enumerate(loader.case_ids(task)):
            case = loader.load_case(task, dicom)
            match = re.search(r'(?:^|[/\\])(p\d{5,})(?:[/\\]|$)', case.cxr_path)
            if not match:
                raise RuntimeError('Reliable patient ID missing')
            def stage(turn):
                return asdict(PublicStage(turn.key, turn.scorer_stage, turn.question,
                    tuple(p.resolve().relative_to(ROOT.resolve()).as_posix() for p in turn.image_paths)))
            key = (task, dicom)
            public[key] = {'task': task, 'dicom': dicom, 'patient_id': match[1],
                           'initial': stage(case.initial), 'turns': [stage(t) for t in case.all_turns if t.key != 'init']}
            PublicCase.from_dict(public[key])
            labels[key] = {'task': task, 'dicom': dicom, 'answers': {t.key: t.answer for t in case.all_turns}}
            hashes = []
            for turn in case.all_turns:
                qa_hashes[turn.source_path.relative_to(ROOT).as_posix()] = sha256_file(turn.source_path)
                for path in turn.image_paths:
                    relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
                    if relative not in image_hashes:
                        image_hashes[relative] = sha256_file(path)
                    if turn.key == 'init':
                        hashes.append(image_hashes[relative])
            rows.append({'task': task, 'dicom': dicom, 'patient_id': match[1], 'index_position': index,
                         'image_sha256': hashes})
    development, evaluation, purged = partition(rows, spec['split']['per_task'])
    # Artifact paths are new relative paths: no canonical old request identities.
    for name, subset in (('development', development), ('evaluation', evaluation)):
        keys = [(r['task'], r['dicom']) for r in subset]
        write(study / (name + '_public.json'), [public[k] for k in keys])
        write(study / (name + '_labels.json'), [labels[k] for k in keys])
    write(study / 'partition.json', {'development': development, 'evaluation': evaluation, 'purged_unused': purged})
    write(study / 'protocol.json', spec)
    model_hashes = read(ROOT / MODEL_FINGERPRINT)['model_hashes']  # weights only, not experimental outcomes
    summary = {'development_cases': len(development), 'development_patients': len({r['patient_id'] for r in development}),
               'evaluation_cases': len(evaluation), 'evaluation_patients': len({r['patient_id'] for r in evaluation}),
               'purged_cases': len(purged), 'evaluation_by_task': dict(Counter(r['task'] for r in evaluation)),
               'development_by_task': dict(Counter(r['task'] for r in development)),
               'patient_overlap': 0, 'original_image_hash_overlap': 0, 'prior_design_exposure_remains': True,
               'untouched_validation': False, 'evaluation_labels_transferred': False, 'gpu_inference_launched': False}
    write(study / 'split_summary.json', summary)
    sources = sorted({p.relative_to(ROOT).as_posix() for p in (ROOT / 'cxreason').rglob('*.py')} |
                     {SOURCE, CONFIG, 'scripts/launch_path1_dev120_refit_v1.sh', 'scripts/score_path1_dev120_refit_v1.py', 'tests/test_path1_dev120_refit.py'})
    inputs = ('development_public.json', 'development_labels.json', 'evaluation_public.json', 'protocol.json', 'partition.json', 'split_summary.json')
    required_images = {p for name in ('development', 'evaluation') for row in read(study / (name + '_public.json'))
                       for turn in [row['initial'], *row['turns']] for p in turn['image_paths']}
    transferred = {p: sha256_file(ROOT / p) for p in sources}
    transferred.update({study.relative_to(ROOT).as_posix() + '/' + name: sha256_file(study / name) for name in inputs})
    transferred.update({p: image_hashes[p] for p in required_images})
    weights = spec['segmenter']['path']
    if sha256_file(ROOT / weights) != spec['segmenter']['sha256']:
        raise RuntimeError('Pretrained segmenter mismatch')
    transferred[weights] = spec['segmenter']['sha256']
    locks = {'created_utc': now(), 'files': transferred, 'model_hashes': model_hashes,
             'evaluation_labels_sha256': sha256_file(study / 'evaluation_labels.json'),
             'source_index_sha256': sha256_file(benchmark / 'dx_by_dicoms.json'), 'source_qa_hashes': qa_hashes,
             'destination': '/home/researcher/path1_dev120_refit_v1_20261010', 'study': STUDY,
             'evaluation_labels_transferred': False, 'clinical_data_on_authorized_spark': True}
    write(study / 'transfer.json', locks)
    status(study, 'constructed_not_launched', **summary)


def export(study):
    locks = read(study / 'transfer.json')
    verify_files(ROOT, locks['files'])
    archive = study / 'workspace.tar'
    if archive.exists():
        raise RuntimeError('Export already exists')
    if any('evaluation_labels' in path for path in locks['files']):
        raise RuntimeError('Evaluation labels must never leave local scoring workspace')
    with tarfile.open(archive, 'w', dereference=True) as handle:
        for relative in sorted(locks['files']):
            handle.add(ROOT / relative, arcname=relative, recursive=False)
        handle.add(study / 'transfer.json', arcname=STUDY + '/transfer.json', recursive=False)
    write(study / 'archive_lock.json', {'sha256': sha256_file(archive), 'bytes': archive.stat().st_size})
    print(json.dumps(read(study / 'archive_lock.json')), flush=True)


def prepare(study):
    os.chdir(ROOT)
    locks = read(study / 'transfer.json')
    verify_files(ROOT, locks['files'])
    verify_files(ROOT / 'model_snapshot', locks['model_hashes'])
    if (study / 'evaluation_labels.json').exists():
        raise RuntimeError('Evaluation labels present on inference workspace')
    runtime = {'packages': {p: importlib.metadata.version(p) for p in PACKAGES}, 'prepared_utc': now(),
               'protocol_sha256': sha256_file(study / 'protocol.json'), 'transfer_sha256': sha256_file(study / 'transfer.json')}
    path = study / 'runtime_lock.json'
    if path.exists():
        old = read(path)
        if any(old[k] != runtime[k] for k in ('packages', 'protocol_sha256', 'transfer_sha256')):
            raise RuntimeError('Runtime freeze drift')
    else:
        write(path, runtime)
    status(study, 'runtime_verified_before_fitting')


def check_runtime(study):
    locks = read(study / 'transfer.json')
    verify_files(ROOT, locks['files'])
    runtime = read(study / 'runtime_lock.json')
    if {p: importlib.metadata.version(p) for p in runtime['packages']} != runtime['packages']:
        raise RuntimeError('Package versions drifted')
    if sha256_file(study / 'transfer.json') != runtime['transfer_sha256']:
        raise RuntimeError('Transfer manifest drifted')
    if (study / 'evaluation_labels.json').exists():
        raise RuntimeError('Evaluation labels must remain off the Spark')
    return read(study / 'protocol.json')


class RawFeatures:
    def __init__(self, study, spec, fresh=False):
        self.study, self.spec, self.fresh = study, spec, fresh
        self.segmenter, self.predictions, self.records, self.images = None, {}, {}, {}
        self.costs = []

    def __call__(self, case):
        key = (case.task, case.dicom)
        if key not in self.records:
            path = Path(case.initial.image_paths[0])
            source = sha256_file(path)
            if self.segmenter is None:
                start = time.perf_counter()
                self.segmenter = ChestXDetSegmenter(cache_dir=(ROOT / self.spec['segmenter']['path']).parent,
                                                   device='cuda', targets=CHESTX_DET_TARGETS)
                if self.segmenter.weights_sha256 != self.spec['segmenter']['sha256']:
                    raise RuntimeError('Loaded segmenter not the predeclared pretrained checkpoint')
                self.costs.append({'phase': 'segmenter_load', 'seconds': time.perf_counter() - start})
            if source not in self.predictions:
                start = time.perf_counter()
                self.predictions[source] = self.segmenter.predict(path)
                self.costs.append({'phase': 'segmentation', 'image_sha256': source, 'seconds': time.perf_counter() - start})
            start = time.perf_counter()
            prediction = self.predictions[source]
            self.records[key] = feature_record(case, prediction)
            write(self.study / 'public_features' / case.task / (case.dicom + '.json'), self.records[key])
            self.costs.append({'phase': 'public_geometry', 'task': case.task, 'seconds': time.perf_counter() - start})
            from PIL import Image
            targets = ('Left Lung', 'Right Lung', 'Heart') if case.task == 'cardiomegaly' else ('Left Lung', 'Right Lung', 'Left Scapula', 'Right Scapula') if case.task == 'projection' else ('Left Lung', 'Right Lung')
            self.images[key] = []
            for target in targets:
                mask = self.study / 'tool_inputs' / (source + '_' + target.replace(' ', '_') + '.png')
                mask.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(prediction.project_mask(target, prediction.original_size).astype('uint8') * 255).save(mask)
                self.images[key].append(mask.relative_to(ROOT).as_posix())
        return copy.deepcopy(self.records[key])

    def image_paths(self, case):
        self(case)
        return tuple(self.images[(case.task, case.dicom)])


def fit(study):
    spec = check_runtime(study)
    cases = [PublicCase.from_dict(r) for r in read(study / 'development_public.json')]
    if Counter(c.task for c in cases) != Counter({task: 10 for task in PATH1_TASKS}):
        raise RuntimeError('Not the fixed 120-case development set')
    if (study / 'policy_seal.json').exists():
        seal = read(study / 'policy_seal.json')
        verify_files(study, seal['files'])
        return
    if (study / 'evaluation').exists():
        raise RuntimeError('Cannot fit after evaluation has started')
    raw = RawFeatures(study, spec)
    features = []
    status(study, 'fresh_development_feature_generation', cases=30, vlm_requests=0)
    for case in cases:
        if case.task in spec['visual_tasks']:
            features.append(raw(case))
            print('DEVELOPMENT_FEATURES ' + str(len(features)) + '/30', flush=True)
    write(study / 'development_features.json', features)
    policy = fit_policy(cases, features, read(study / 'development_labels.json'), spec)
    policy.update(protocol_sha256=sha256_file(study / 'protocol.json'),
                  development_public_sha256=sha256_file(study / 'development_public.json'),
                  development_labels_sha256=sha256_file(study / 'development_labels.json'),
                  development_features_sha256=sha256_file(study / 'development_features.json'))
    write(study / 'policy.json', policy)
    write(study / 'fitting_accounting.json', {'phases': raw.costs, 'visual_development_cases': len(features),
                                           'reserved_unsupported_development_cases': len(cases) - len(features), 'vlm_requests': 0})
    write(study / 'policy_seal.json', {'frozen_utc': now(), 'files': {name: sha256_file(study / name) for name in
          ('policy.json', 'development_features.json', 'fitting_accounting.json')},
          'evaluation_inference_started': False, 'evaluation_labels_accessed': False})
    # Public summaries never print patient identifiers, labels or raw responses.
    status(study, 'new_policy_frozen_before_evaluation', gates={task: {stage: p['enabled'] for stage, p in gates.items()}
           for task, gates in policy['tasks'].items()})


class Generator:
    def __init__(self, spec):
        self.spec, self.session, self.calls, self.load_seconds = spec, None, 0, 0.0

    def __call__(self, case, turn, query, images, history, sample, sampled):
        from cxreason.modeling.medgemma_session import MedGemmaSession
        request = {'task': case.task, 'dicom': case.dicom, 'key': turn.key, 'query': query,
                   'images': list(images), 'history': copy.deepcopy(history), 'sample': sample, 'sampled': sampled,
                   'settings': self.spec['generation']}
        request['sampling_seed'] = int(digest([self.spec['seed'], request])[:8], 16) % (2**31) if sampled else None
        request['image_hashes'] = {p: sha256_file(Path(p)) for p in sorted(set(images) | {p for r in history for p in r['images']})}
        if self.session is None:
            start = time.perf_counter()
            self.session = MedGemmaSession(ROOT / 'model_snapshot', self.spec['generation']['image_size'], self.spec['generation']['max_new_tokens'])
            self.load_seconds = time.perf_counter() - start
        start = time.perf_counter()
        value = self.session.generate_with_metadata(query=query, image_paths=[Path(p) for p in images],
            history=[(r['question'], [Path(p) for p in r['images']], r['response']) for r in history],
            temperature=self.spec['generation']['sample_temperature'] if sampled else 0.0,
            top_p=self.spec['generation']['sample_top_p'] if sampled else 1.0, sampling_seed=request['sampling_seed'])
        self.calls += 1
        return {'request': request, 'request_sha256': digest(request), 'response': value.text,
                'input_tokens': value.input_tokens, 'output_tokens': value.generated_tokens,
                'model_seconds': time.perf_counter() - start, 'fresh_physical_request': True}


def save_case(folder, relative, record):
    write(folder / relative, record)
    write(folder / (relative + '.sha256.json'), {'sha256': sha256_file(folder / relative)})


def completed_case(folder, relative):
    path = folder / relative
    checksum = folder / (relative + '.sha256.json')
    if not path.exists() and not checksum.exists():
        return None
    if not path.exists() or not checksum.exists() or sha256_file(path) != read(checksum)['sha256']:
        raise RuntimeError('Unsealed intermediate case: ' + relative)
    return read(path)


def e1(study, spec, cases, policy, generator, provider):
    folder = study / 'evaluation'
    for arm in spec['arms']:
        arm_dir = folder / arm
        seal_path = arm_dir / 'seal.json'
        if seal_path.exists():
            verify_files(arm_dir, read(seal_path)['files'])
            continue
        status(study, 'evaluation_arm_running_unscored', arm=arm, cases=len(cases))
        for index, case in enumerate(cases):
            relative = 'cases/' + case.task + '/' + case.dicom + '.json'
            if completed_case(arm_dir, relative) is not None:
                continue
            if arm == 'native':
                initial = generator(case, case.initial, case.initial.question, case.initial.image_paths, [], 0, False)
                prefix = [{'key': 'init', 'question': case.initial.question, 'images': list(case.initial.image_paths), 'response': initial['response']}]
                baseline = None
            else:
                baseline = completed_case(folder / 'native', relative)
                if baseline is None:
                    raise RuntimeError('Common fresh native record missing')
                initial, prefix = baseline['initial_call'], baseline['prefix']
            record = run_trace(case=case, arm=arm, prefix=prefix, generate=generator, provider=provider,
                               budget=CallBudget(None), baseline=baseline)
            record['initial_call'] = initial
            record['policy_sha256'] = sha256_file(study / 'policy.json')
            save_case(arm_dir, relative, record)
            status(study, 'evaluation_arm_running_unscored', arm=arm, completed=index + 1, cases=len(cases),
                   fresh_physical_requests_this_process=generator.calls)
        write(seal_path, {'files': file_set(arm_dir), 'cases': len(cases), 'arm': arm,
                         'policy_sha256': sha256_file(study / 'policy.json'), 'sealed_utc': now(), 'scored': False})
    write(folder / 'all_arms_seal.json', {'files': {arm + '/seal.json': sha256_file(folder / arm / 'seal.json') for arm in spec['arms']},
                                       'cases_per_arm': len(cases), 'all_outputs_sealed_unscored': True})


def budgets(study, spec, cases, generator, provider):
    selected = [c for c in cases if c.task in spec['budget']['tasks']]
    folder = study / 'budgets'
    for ceiling in spec['budget']['ceilings_per_task']:
        for arm in spec['budget']['arms']:
            run_dir = folder / (arm + '_' + str(ceiling))
            if (run_dir / 'seal.json').exists():
                verify_files(run_dir, read(run_dir / 'seal.json')['files'])
                continue
            allowance = {task: CallBudget(ceiling) for task in spec['budget']['tasks']}
            status(study, 'budget_run_unscored', arm=arm, ceiling_per_task=ceiling)
            for case in selected:
                relative = 'cases/' + case.task + '/' + case.dicom + '.json'
                saved = completed_case(run_dir, relative)
                if saved is not None:
                    allowance[case.task].spent += saved['incremental_calls']
                    continue
                native = completed_case(study / 'evaluation/native', relative)
                budget = allowance[case.task]
                if budget.spent >= ceiling:
                    record = copy.deepcopy(native)
                    record.update(arm=arm, calls=[], actions=[], incremental_calls=0, not_admitted_budget_exhausted=True)
                else:
                    record = run_trace(case=case, arm=arm, prefix=native['prefix'], generate=generator, provider=provider,
                                       budget=budget, baseline=native, samples=spec['budget']['samples'])
                record['policy_sha256'] = sha256_file(study / 'policy.json')
                save_case(run_dir, relative, record)
            write(run_dir / 'seal.json', {'files': file_set(run_dir), 'cases': len(selected), 'arm': arm,
                  'ceiling_per_task': ceiling, 'spent_by_task': {t: b.spent for t, b in allowance.items()}, 'scored': False})


def matched(study, spec, cases, generator, provider):
    selected = [c for c in cases if c.task == spec['matched_prefix']['task']]
    folder = study / 'matched_prefix'
    for arm in spec['matched_prefix']['arms']:
        arm_dir = folder / arm
        if (arm_dir / 'seal.json').exists():
            verify_files(arm_dir, read(arm_dir / 'seal.json')['files'])
            continue
        status(study, 'matched_prefix_run_unscored', arm=arm, cases=len(selected))
        for index, case in enumerate(selected):
            relative = 'cases/' + case.task + '/' + case.dicom + '.json'
            if completed_case(arm_dir, relative) is not None:
                continue
            native = completed_case(study / 'evaluation/native', relative)
            target = next(t for t in case.turns if t.scorer_stage == 'bodypart')
            before = list(native['prefix'])
            target_index = next(i for i, t in enumerate(case.turns) if t.key == target.key)
            before.extend(copy.deepcopy(r['accepted_input']) for r in native['outputs'][:target_index])
            # A target-only branch reuses only this NEW native experiment.
            def target_provider(c, turn, history):
                return provider(c, turn, history) if turn.key == target.key else Evidence()
            # Tools-only is target-only; later turns must be native, not stopped.
            target_case = PublicCase(case.task, case.dicom, case.patient_id, case.initial, (target,))
            record = run_trace(case=target_case, arm=arm, prefix=before, generate=generator,
                               provider=target_provider, budget=CallBudget(None), baseline={'outputs': [native['outputs'][target_index]]})
            if record['complete_suffix']:
                suffix_case = PublicCase(case.task, case.dicom, case.patient_id, case.initial, case.turns[target_index + 1:])
                accepted = before + [copy.deepcopy(record['outputs'][0]['accepted_input'])]
                suffix = run_trace(case=suffix_case, arm='native', prefix=accepted, generate=generator, provider=target_provider,
                                   budget=CallBudget(None), baseline=native)
                record['outputs'].extend(suffix['outputs'])
                record['calls'].extend(suffix['calls'])
                record['actions'].extend(suffix['actions'])
                record['evidence_timing'].extend(suffix['evidence_timing'])
                record['incremental_calls'] += suffix['incremental_calls']
                record['observed_wall_seconds'] += suffix['observed_wall_seconds']
                record['complete_suffix'] = suffix['complete_suffix']
            record.update(target_key=target.key, common_prefix_sha256=digest(before), policy_sha256=sha256_file(study / 'policy.json'))
            save_case(arm_dir, relative, record)
            status(study, 'matched_prefix_run_unscored', arm=arm, completed=index + 1, cases=len(selected))
        write(arm_dir / 'seal.json', {'files': file_set(arm_dir), 'cases': len(selected), 'arm': arm, 'scored': False})


def run(study):
    spec = check_runtime(study)
    verify_files(ROOT / 'model_snapshot', read(study / 'transfer.json')['model_hashes'])
    seal = read(study / 'policy_seal.json')
    verify_files(study, seal['files'])
    policy = read(study / 'policy.json')
    if policy['protocol_sha256'] != sha256_file(study / 'protocol.json'):
        raise RuntimeError('Policy was not fitted under this protocol')
    # Development references are NOT read by this command or the provider.
    cases = [PublicCase.from_dict(r) for r in read(study / 'evaluation_public.json')]
    raw, generator = RawFeatures(study, spec), Generator(spec)
    provider = RefitEvidence(policy, raw, raw.image_paths)
    e1(study, spec, cases, policy, generator, provider)
    budgets(study, spec, cases, generator, provider)
    matched(study, spec, cases, generator, provider)
    write(study / 'public_feature_seal.json', {'features': file_set(study / 'public_features'),
          'mask_images': file_set(study / 'tool_inputs'), 'sealed_utc': now(), 'scored': False})
    write(study / 'run_accounting.json', {'new_physical_requests_this_process': generator.calls,
          'vlm_model_load_seconds': generator.load_seconds, 'tool_phases_this_process': raw.costs,
          'boundary': 'shared fresh native prefixes; cache reuse only inside this new experiment; standalone logical costs must count shared queries'})
    status(study, 'queued_generation_completed_unscored', cases_per_arm=len(cases),
           timing_pending_separate_fresh_processes=True, external_diagnosis_rerun_pending=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('construct', 'export', 'prepare', 'fit', 'run'))
    args = parser.parse_args()
    study = ROOT / STUDY
    os.chdir(ROOT)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    try:
        globals()[args.command](study)
    except BaseException as exc:
        if args.command not in {'construct', 'export'}:
            status(study, 'stopped_with_error', command=args.command, error_type=type(exc).__name__)
        raise


if __name__ == '__main__':
    main()
