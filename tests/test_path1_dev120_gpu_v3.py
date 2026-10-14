import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from medgemma_gpu_only_v3 import GPUOnlyMedGemmaSession, validate_placement
from cxreason.modeling.medgemma_session import MedGemmaSession


def model(device='cuda:0', mapping=None):
    tensor = SimpleNamespace(device=device, dtype='torch.bfloat16',
        is_floating_point=lambda: True, numel=lambda: 2, element_size=lambda: 2)
    return SimpleNamespace(named_parameters=lambda: [('weight', tensor)],
        named_buffers=lambda: [('buffer', tensor)], hf_device_map=mapping)


@pytest.mark.parametrize('mapping', [None, {}, {'': 'cuda:0'}, {'': 0}])
def test_actual_devices_decide_even_without_legacy_metadata(mapping):
    assert validate_placement(model(mapping=mapping))['cpu_or_disk_offload'] is False


@pytest.mark.parametrize('device', ['cpu', 'meta', 'cuda:1'])
def test_missing_legacy_metadata_never_permits_wrong_tensor_devices(device):
    with pytest.raises(RuntimeError):
        validate_placement(model(device=device))


@pytest.mark.parametrize('mapping', [{'': 'cpu'}, {'': 'disk'}, {'': 'meta'}])
def test_existing_offload_metadata_fails_closed(mapping):
    with pytest.raises(RuntimeError):
        validate_placement(model(mapping=mapping))


def test_generation_is_still_inherited_without_changes():
    assert GPUOnlyMedGemmaSession.generate_with_metadata is MedGemmaSession.generate_with_metadata
    assert GPUOnlyMedGemmaSession.generate is MedGemmaSession.generate
