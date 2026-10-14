"""Frozen external visual representation; no labels, references or option tuning."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

from cxreason.path1.external_cardiomegaly_format import rebind_public_case
from cxreason.vision.chestx_det import sha256_file

PANEL_GROUPS = {
    "bodypart_0": ("Heart", "Left Clavicle", "Right Clavicle", "Left Scapula"),
    "bodypart_1": ("thoracic_width", "Right Scapula", "Left Lung", "Right Lung"),
}
ORDER_DOMAIN = "vindr-input-adapter-v4:panel-order:"


def panel_order(image_id, key):
    return sorted(PANEL_GROUPS[key], key=lambda target: hashlib.sha256(
        (ORDER_DOMAIN + image_id + ":" + key + ":" + target).encode()).hexdigest())


def normalize_pixels(values, monochrome):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all() or monochrome not in ("MONOCHROME1", "MONOCHROME2"):
        raise ValueError("Unsupported or invalid single-frame grayscale pixels")
    low, high = float(values.min()), float(values.max())
    if high <= low:
        raise ValueError("Constant image cannot be rendered")
    values = (values - low) / (high - low)
    if monochrome == "MONOCHROME1":
        values = 1 - values
    return np.rint(values * 255).clip(0, 255).astype(np.uint8)


def render_dicom(source, destination):
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut
    ds = pydicom.dcmread(source)
    if int(getattr(ds, "NumberOfFrames", 1)) != 1 or int(ds.SamplesPerPixel) != 1:
        raise ValueError("Only single-frame monochrome DICOM supported")
    view = str(getattr(ds, "ViewPosition", "")).strip().upper()
    # Never invent a PA/AP acquisition view from a diagnosis, filename or image.
    if view not in ("PA", "AP"):
        raise ValueError("Missing or unsupported DICOM ViewPosition; retained as adapter failure")
    values = apply_voi_lut(apply_modality_lut(ds.pixel_array, ds), ds, index=0, prefer_lut=True)
    image = normalize_pixels(values, str(ds.PhotometricInterpretation))
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(destination, format="PNG")
    return {"view": view, "source_dicom_sha256": sha256_file(source),
            "rendered_sha256": sha256_file(destination), "size": [image.shape[1], image.shape[0]],
            "patient_identifier_recorded": False}


def ruler_mask(lungs):
    result = np.zeros_like(lungs, dtype=bool)
    ys, xs = np.where(lungs)
    if not len(xs):
        return result
    left, right = int(xs.min()), int(xs.max())
    middle = int((ys.min() + ys.max()) // 2)
    cap = max(1, round(lungs.shape[0] * .01))
    result[middle, left:right + 1] = True
    result[max(0, middle-cap):min(lungs.shape[0], middle+cap+1), [left, right]] = True
    return result


def construct_panels(image_id, radiograph, baseline, directory, producer_sha):
    if baseline.source_sha256 != sha256_file(radiograph):
        raise ValueError("Panel prediction source drift")
    with Image.open(radiograph) as original:
        pixels = np.asarray(original.convert("RGB"))
    size = (pixels.shape[1], pixels.shape[0])
    lungs = baseline.project_mask(("Left Lung", "Right Lung"), size)
    panels, mapping = {}, {}
    for key in PANEL_GROUPS:
        panels[key], mapping[key] = [], []
        for index, target in enumerate(panel_order(image_id, key)):
            mask = ruler_mask(lungs) if target == "thoracic_width" else baseline.project_mask(target, size)
            shown = pixels.copy()
            shown[mask] = [255, 0, 0]
            path = directory / f"{key}_{index}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(shown).save(path, format="PNG")
            panels[key].append({"path": str(path), "sha256": sha256_file(path),
                "source_image_sha256": baseline.source_sha256, "origin": "frozen_prediction_proposal",
                "producer_sha256": producer_sha})
            mapping[key].append({"position": index + 1, "letter": chr(97 + index), "predicted_structure": target})
    return panels, mapping


def instantiate(template, image_id, rendered, metadata, panels):
    return rebind_public_case(template, {"image_id": image_id, "view": metadata["view"],
        "radiograph": {"path": str(rendered), "sha256": metadata["rendered_sha256"]},
        "candidate_panels": panels})
