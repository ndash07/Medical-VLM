"""GPU-only placement with actual-device verification for Transformers 5.

The failed v2 preflight remains preserved. Transformers may omit the legacy
hf_device_map attribute for whole-model placement; tensor devices are decisive.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from cxreason.modeling.medgemma_session import MedGemmaSession


def validate_placement(model):
    tensors = [*model.named_parameters(), *model.named_buffers()]
    if not tensors or any(str(value.device) != 'cuda:0' for _, value in tensors):
        raise RuntimeError('Every parameter and buffer must actually reside on cuda:0')
    mapping = getattr(model, 'hf_device_map', {}) or {}
    if any(str(value) not in {'0', 'cuda', 'cuda:0'} for value in mapping.values()):
        raise RuntimeError('CPU, disk or meta device dispatch is forbidden')
    if any(value.is_floating_point() and str(value.dtype) != 'torch.bfloat16'
           for _, value in model.named_parameters()):
        raise RuntimeError('Frozen bfloat16 parameter dtype changed')
    return {
        'parameter_devices': dict(Counter(str(value.device) for _, value in model.named_parameters())),
        'buffer_devices': dict(Counter(str(value.device) for _, value in model.named_buffers())),
        'hf_device_map': {key: str(value) for key, value in mapping.items()},
        'legacy_dispatch_metadata_present': bool(mapping),
        'verification': 'all actual parameter and buffer devices; reject any non-CUDA tensor',
        'parameter_bytes': sum(value.numel() * value.element_size() for _, value in model.named_parameters()),
        'cpu_or_disk_offload': False,
    }


class GPUOnlyMedGemmaSession(MedGemmaSession):
    def __init__(self, model_path: Path, img_size: int, max_new_tokens: int):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; refusing CPU fallback')
        self._torch = torch
        self.img_size = img_size
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map={'': 'cuda:0'}, local_files_only=True)
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.placement = validate_placement(self.model)
