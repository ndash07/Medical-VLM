"""Separate GPU-only restart of the unchanged, sealed dev120 scientific study.

No refitting, scoring, prompt edits, quantization, truncation or old output reuse.
Relative input/output paths deliberately stay identical in a NEW workspace so
request-specific sampling seeds do not change merely because of path renaming.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import run_path1_dev120_refit_v1 as frozen
from medgemma_gpu_only_v2 import GPUOnlyMedGemmaSession

AMENDMENT = 'outputs/path1_dev120_gpu_v2_20261011'
SOURCES = ('scripts/medgemma_gpu_only_v2.py', 'scripts/run_path1_dev120_gpu_v2.py',
           'scripts/launch_path1_dev120_gpu_v2.sh', 'tests/test_path1_dev120_gpu_v2.py')
POLICY_SHA256 = '2f99ad145e0cd86ac25b34b9b8018435cece401647bb55ffc3120ca5ad1898c4'
BENCHMARK_CASES = 2


def scientific_checks(study):
    spec = frozen.check_runtime(study)
    frozen.verify_files(ROOT / 'model_snapshot', frozen.read(study / 'transfer.json')['model_hashes'])
    frozen.verify_files(study, frozen.read(study / 'policy_seal.json')['files'])
    if frozen.sha256_file(study / 'policy.json') != POLICY_SHA256:
        raise RuntimeError('Refitted controller changed; this is a placement-only amendment')
    policy = frozen.read(study / 'policy.json')
    if policy['protocol_sha256'] != frozen.sha256_file(study / 'protocol.json'):
        raise RuntimeError('Scientific protocol mismatch')
    return spec, policy


def prepare(study, amendment, cpu_study):
    spec, _ = scientific_checks(study)
    if any((study / name).exists() for name in ('evaluation', 'budgets', 'matched_prefix', 'run_accounting.json')):
        raise RuntimeError('GPU restart must begin without copied evaluation outputs')
    if (amendment / 'runtime_amendment.json').exists():
        raise RuntimeError('Runtime amendment already frozen; refusing overwrite')
    cases = frozen.read(study / 'evaluation_public.json')[:BENCHMARK_CASES]
    requests = []
    for case in cases:
        relative = 'cases/' + case['task'] + '/' + case['dicom'] + '.json'
        record = frozen.completed_case(cpu_study / 'evaluation/native', relative)
        if record is None:
            raise RuntimeError('Predeclared timing-reference case not sealed')
        for call in [record['initial_call'], *record['calls']]:
            if frozen.digest(call['request']) != call['request_sha256']:
                raise RuntimeError('Timing-reference request drift')
            requests.append({
                'request': call['request'], 'request_sha256': call['request_sha256'],
                'cpu_model_seconds': call['model_seconds'],
                'cpu_input_tokens': call['input_tokens'], 'cpu_output_tokens': call['output_tokens'],
                'cpu_response_sha256': frozen.digest(call['response']),
            })
    frozen.write(amendment / 'benchmark_requests.json', requests)
    files = {name: frozen.sha256_file(ROOT / name) for name in SOURCES}
    files[(amendment / 'benchmark_requests.json').relative_to(ROOT).as_posix()] = frozen.sha256_file(amendment / 'benchmark_requests.json')
    for name in ('policy.json', 'policy_seal.json', 'protocol.json', 'runtime_lock.json', 'transfer.json',
                 'development_public.json', 'evaluation_public.json', 'partition.json'):
        files[(study / name).relative_to(ROOT).as_posix()] = frozen.sha256_file(study / name)
    frozen.write(amendment / 'runtime_amendment.json', {
        'id': 'path1_dev120_gpu_v2_20261011', 'frozen_utc': frozen.now(), 'files': files,
        'scientific_protocol_sha256': frozen.sha256_file(study / 'protocol.json'),
        'policy_sha256': POLICY_SHA256, 'change': 'device_map auto -> entire model cuda:0',
        'inherited_generation_method': 'MedGemmaSession.generate_with_metadata unchanged',
        'generation_settings': spec['generation'], 'seed': spec['seed'],
        'relative_paths_unchanged_to_preserve_sampling_seeds': True,
        'previous_cpu_outputs_used_for_evaluation': False,
        'previous_cpu_outputs_used_only_for_matched_runtime_benchmark': True,
        'cpu_reference_study': str(cpu_study), 'benchmark_cases': BENCHMARK_CASES,
        'benchmark_selection': 'first two evaluation cases in frozen public-input order; no labels or scores',
        'benchmark_requests': len(requests), 'evaluation_labels_accessed': False,
        'retrospective_prior_design_exposure_remains': True, 'untouched_validation': False,
    })
    print(json.dumps({'state': 'placement_only_amendment_frozen', 'benchmark_requests': len(requests),
                      'policy_sha256': POLICY_SHA256}), flush=True)


def verify_amendment(study, amendment):
    spec, policy = scientific_checks(study)
    manifest = frozen.read(amendment / 'runtime_amendment.json')
    frozen.verify_files(ROOT, manifest['files'])
    return spec, policy


class GPUGenerator(frozen.Generator):
    def __init__(self, spec, amendment):
        super().__init__(spec)
        self.amendment = amendment

    def __call__(self, *args, **kwargs):
        if self.session is None:
            start = time.perf_counter()
            self.session = GPUOnlyMedGemmaSession(ROOT / 'model_snapshot',
                self.spec['generation']['image_size'], self.spec['generation']['max_new_tokens'])
            self.load_seconds = time.perf_counter() - start
            frozen.write(self.amendment / 'gpu_placement.json', {
                'verified_utc': frozen.now(), 'model_load_seconds': self.load_seconds,
                **self.session.placement,
            })
            print(json.dumps({'state': 'gpu_only_model_loaded', 'seconds': self.load_seconds,
                              'cpu_or_disk_offload': False}), flush=True)
        return super().__call__(*args, **kwargs)


def benchmark(study, amendment):
    spec, _ = verify_amendment(study, amendment)
    folder = amendment / 'benchmark'
    if folder.exists():
        raise RuntimeError('Benchmark already exists; refusing overwrite')
    generator = GPUGenerator(spec, amendment)
    measured = []
    for index, reference in enumerate(frozen.read(amendment / 'benchmark_requests.json')):
        request = reference['request']
        call = generator(SimpleNamespace(task=request['task'], dicom=request['dicom']),
            SimpleNamespace(key=request['key']), request['query'], request['images'],
            request['history'], request['sample'], request['sampled'])
        if call['request_sha256'] != reference['request_sha256']:
            raise RuntimeError('GPU benchmark did not replay the identical frozen request')
        frozen.save_case(folder, str(index) + '.json', {'reference': reference, 'gpu_call': call})
        measured.append((reference, call))
        print(json.dumps({'state': 'gpu_benchmark_running', 'requests': index + 1,
                          'gpu_seconds': call['model_seconds'], 'output_tokens': call['output_tokens']}), flush=True)
    cpu_seconds = sum(ref['cpu_model_seconds'] for ref, _ in measured)
    gpu_seconds = sum(call['model_seconds'] for _, call in measured)
    report = {
        'completed_utc': frozen.now(), 'requests': len(measured),
        'matched_cpu_seconds': cpu_seconds, 'matched_gpu_seconds': gpu_seconds,
        'matched_wall_speedup': cpu_seconds / gpu_seconds,
        'cpu_output_tokens': sum(ref['cpu_output_tokens'] for ref, _ in measured),
        'gpu_output_tokens': sum(call['output_tokens'] for _, call in measured),
        'input_token_counts_identical': all(ref['cpu_input_tokens'] == call['input_tokens'] for ref, call in measured),
        'response_text_hashes_identical': sum(ref['cpu_response_sha256'] == frozen.digest(call['response']) for ref, call in measured),
        'median_gpu_request_seconds': statistics.median(call['model_seconds'] for _, call in measured),
        'gpu_model_load_seconds': generator.load_seconds, 'policy_sha256': POLICY_SHA256,
        'benchmark_outputs_reused_for_evaluation': False,
        'boundary': 'two cases from one task; not representative of all stages, tasks or evidence-enriched histories; not scored',
    }
    frozen.write(folder / 'report.json', report)
    frozen.write(folder / 'seal.json', {'files': frozen.file_set(folder), 'scored': False})
    print(json.dumps(report), flush=True)


def run(study, amendment):
    spec, policy = verify_amendment(study, amendment)
    benchmark_dir = amendment / 'benchmark'
    frozen.verify_files(benchmark_dir, frozen.read(benchmark_dir / 'seal.json')['files'])
    cases = [frozen.PublicCase.from_dict(row) for row in frozen.read(study / 'evaluation_public.json')]
    raw = frozen.RawFeatures(study, spec)
    generator = GPUGenerator(spec, amendment)
    provider = frozen.RefitEvidence(policy, raw, raw.image_paths)
    frozen.e1(study, spec, cases, policy, generator, provider)
    frozen.budgets(study, spec, cases, generator, provider)
    frozen.matched(study, spec, cases, generator, provider)
    frozen.write(study / 'public_feature_seal.json', {
        'features': frozen.file_set(study / 'public_features'),
        'mask_images': frozen.file_set(study / 'tool_inputs'), 'sealed_utc': frozen.now(), 'scored': False})
    frozen.write(study / 'run_accounting.json', {
        'new_physical_requests_this_process': generator.calls, 'vlm_model_load_seconds': generator.load_seconds,
        'tool_phases_this_process': raw.costs,
        'runtime_amendment_sha256': frozen.sha256_file(amendment / 'runtime_amendment.json'),
        'boundary': 'GPU-only outputs in separate workspace; shared fresh native prefixes only within this run; standalone logical costs count shared queries'})
    frozen.status(study, 'queued_generation_completed_unscored', cases_per_arm=len(cases),
        timing_pending_separate_fresh_processes=True, external_diagnosis_rerun_pending=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'benchmark', 'run'))
    parser.add_argument('--cpu-study', type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    study, amendment = ROOT / frozen.STUDY, ROOT / AMENDMENT
    try:
        if args.command == 'prepare':
            if args.cpu_study is None:
                parser.error('prepare needs the explicitly identified old timing-reference study')
            prepare(study, amendment, args.cpu_study)
        elif args.command == 'benchmark':
            benchmark(study, amendment)
        else:
            run(study, amendment)
    except BaseException as exc:
        frozen.write(amendment / (args.command + '_failure.json'), {
            'utc': frozen.now(), 'error_type': type(exc).__name__, 'cpu_fallback_allowed': False})
        raise


if __name__ == '__main__':
    main()
