import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from medgemma_gpu_only_v2 import GPUOnlyMedGemmaSession, validate_placement
from cxreason.modeling.medgemma_session import MedGemmaSession, MedGemmaGeneration
import run_path1_dev120_gpu_v2 as gpu
import run_path1_dev120_refit_v1 as frozen


def tensor(device='cuda:0', dtype='torch.bfloat16'):
    return SimpleNamespace(device=device, dtype=dtype, numel=lambda: 2,
                           element_size=lambda: 2, is_floating_point=lambda: True)


def model(device='cuda:0', mapping=None, buffer_device='cuda:0', dtype='torch.bfloat16'):
    return SimpleNamespace(named_parameters=lambda: [('weight', tensor(device, dtype))],
        named_buffers=lambda: [('buffer', tensor(buffer_device))],
        hf_device_map={'': 'cuda:0'} if mapping is None else mapping)


def test_only_loader_is_overridden():
    assert GPUOnlyMedGemmaSession.generate is MedGemmaSession.generate
    assert GPUOnlyMedGemmaSession.generate_with_metadata is MedGemmaSession.generate_with_metadata


@pytest.mark.parametrize('value', [model(device='cpu'), model(device='meta'),
    model(mapping={'': 'cpu'}), model(mapping={'': 'disk'}), model(mapping={}),
    model(buffer_device='cpu'), model(dtype='torch.float16')])
def test_offload_or_dtype_drift_fails_closed(value):
    with pytest.raises(RuntimeError):
        validate_placement(value)


def test_gpu_placement_report():
    report = validate_placement(model())
    assert report['parameter_bytes'] == 4
    assert report['parameter_devices'] == {'cuda:0': 1}
    assert report['cpu_or_disk_offload'] is False


@pytest.mark.parametrize('sampled', [False, True])
def test_generator_request_and_sampling_seed_are_unchanged(monkeypatch, tmp_path, sampled):
    monkeypatch.setattr(frozen, 'sha256_file', lambda path: 'image-hash')
    class FakeSession:
        placement = {'cpu_or_disk_offload': False}
        def __init__(self, *args):
            pass
        def generate_with_metadata(self, **kwargs):
            return MedGemmaGeneration('FINAL ANSWER: (A)', 100, 8)
    monkeypatch.setattr(gpu, 'GPUOnlyMedGemmaSession', FakeSession)
    spec = {'seed': 20261010, 'generation': {'image_size': 1024,
        'max_new_tokens': 4096, 'sample_temperature': .7, 'sample_top_p': .9}}
    baseline = frozen.Generator(spec)
    baseline.session = FakeSession()
    improved = gpu.GPUGenerator(spec, tmp_path)
    args = (SimpleNamespace(task='t', dicom='d'), SimpleNamespace(key='bodypart'),
            'unchanged query', ['same-relative-path.png'],
            [{'question': 'prior query', 'images': ['history.png'], 'response': 'prior response'}], 2, sampled)
    before, after = baseline(*args), improved(*args)
    assert before['request'] == after['request']
    assert before['request_sha256'] == after['request_sha256']
    assert before['response'] == after['response']
    assert improved.calls == 1


def test_amendment_uses_exact_frozen_policy():
    assert gpu.POLICY_SHA256 == '2f99ad145e0cd86ac25b34b9b8018435cece401647bb55ffc3120ca5ad1898c4'
    assert gpu.BENCHMARK_CASES == 2
