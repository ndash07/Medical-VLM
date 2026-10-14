"""Label-free format rebinding, not a VinDr protocol or candidate generator.

Questions/options come unchanged from a specified public development template,
apart from the explicit acquisition-view sentence. No reference files, masks,
diagnostic labels, controller outputs or correctness-dependent mappings enter
this interface. A complete external freeze must approve the template inventory,
candidate producer and DICOM rendering before this can be used externally.
"""
from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

from cxreason.path1.experiment_suite import PublicCase, digest
from cxreason.path1.practical_verifiers import parse_mcq_options
from cxreason.vision.chestx_det import sha256_file

VIEWS = {"PA": "PA (Posteroanterior)", "AP": "AP (Anteroposterior)"}
VIEW_PATTERN = r"\b(?:PA \(Posteroanterior\)|AP \(Anteroposterior\))"
ORIGINS = {"existing_development_public_panel", "frozen_prediction_proposal"}


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{name}: missing, unknown or private fields")


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Invalid SHA256 fingerprint")
    return value


def _image(row, *, candidate, original_hash, verify_files):
    fields = {"path", "sha256"}
    if candidate:
        fields |= {"source_image_sha256", "origin", "producer_sha256"}
    _keys(row, fields, "candidate" if candidate else "radiograph")
    fingerprint = _sha(row["sha256"])
    if not isinstance(row["path"], str) or not row["path"]:
        raise ValueError("Missing public image path")
    if candidate:
        if row["origin"] not in ORIGINS:
            raise ValueError("Evaluation-reference/unknown candidate origin is forbidden")
        if _sha(row["source_image_sha256"]) != original_hash:
            raise ValueError("Candidate belongs to a different radiograph")
        _sha(row["producer_sha256"])
    if verify_files and sha256_file(Path(row["path"])) != fingerprint:
        raise ValueError("Public image fingerprint drift")
    return row["path"]


def rebind_public_case(template: PublicCase, public_inputs: dict, *, verify_files=True):
    """Return a PublicCase and an audit record; never generate options or evidence.

    Candidate fingerprints attest bytes and declared lineage only, not clinical
    validity or an approved producer. The caller must verify that producer
    independently against its complete pre-inference lock.
    """
    template = PublicCase.from_dict(asdict(template))
    if template.task != "cardiomegaly":
        raise ValueError("Only Cardiomegaly templates can be rebound")
    _keys(public_inputs, {"image_id", "view", "radiograph", "candidate_panels"}, "public inputs")
    image_id = public_inputs["image_id"]
    if not isinstance(image_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
        raise ValueError("Invalid public image identifier")
    view = public_inputs["view"]
    if not isinstance(view, str) or view not in VIEWS:
        raise ValueError("An explicit PA/AP view is required; never infer it from labels")
    if len(re.findall(VIEW_PATTERN, template.initial.question)) != 1:
        raise ValueError("Template must declare exactly one recognized acquisition view")
    if len(template.initial.image_paths) != 1:
        raise ValueError("Template requires exactly one original radiograph")
    anatomy = {t.key: t for t in template.turns if t.scorer_stage == "bodypart"}
    if not anatomy:
        raise ValueError("Anatomy panels may not be bypassed")
    panels = public_inputs["candidate_panels"]
    _keys(panels, anatomy, "candidate panels")
    # Only an original image at init, candidate images at anatomy, and textual
    # questions elsewhere are supported by this deliberately narrow mapping.
    if any(t.image_paths for t in template.turns if t.key not in anatomy):
        raise ValueError("Template has unsupported non-anatomy image inputs")
    raw_hash = _sha(public_inputs["radiograph"].get("sha256")) if isinstance(public_inputs["radiograph"], dict) else None
    original = _image(public_inputs["radiograph"], candidate=False,
                      original_hash=raw_hash, verify_files=verify_files)
    case_dict = asdict(template)
    case_dict.update(dicom=image_id, patient_id="")
    # Empty patient_id is intentional: a released image ID is NOT a patient ID.
    case_dict["initial"]["question"] = re.sub(VIEW_PATTERN, VIEWS[view], template.initial.question)
    case_dict["initial"]["image_paths"] = [original]
    for row in case_dict["turns"]:
        if row["key"] not in anatomy:
            continue
        candidates = panels[row["key"]]
        if not isinstance(candidates, (list, tuple)) or len(candidates) != len(anatomy[row["key"]].image_paths):
            raise ValueError("Candidate count differs from unchanged option space")
        if not candidates:
            raise ValueError("Empty anatomy panels cannot certify an anatomy prefix")
        letters = {chr(ord("a") + i) for i in range(len(candidates))}
        if not letters <= set(parse_mcq_options(row["question"])):
            raise ValueError("Candidate/option mismatch")
        row["image_paths"] = [_image(c, candidate=True, original_hash=raw_hash,
                                      verify_files=verify_files) for c in candidates]
    result = PublicCase.from_dict(case_dict)
    audit = {
        "adapter": "external_cardiomegaly_format_v1",
        "template_sha256": digest(asdict(template)),
        "public_case_sha256": digest(asdict(result)),
        "input_manifest_sha256": digest(public_inputs),
        "stage_question_hashes": {t.key: digest(t.question) for t in (result.initial, *result.turns)},
        "view": view,
        "sampling_unit": "image; patient independence not established",
        "template_and_candidate_producer_require_external_freeze": True,
        "external_execution_authorized": False,
        "label_or_reference_files_opened": False,
    }
    return result, audit
