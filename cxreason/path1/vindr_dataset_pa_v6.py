"""Approved PA assignment from official release provenance, not image review."""
from __future__ import annotations

import json
from pathlib import Path

from cxreason.path1.vindr_view_review_v5 import render_for_review
from cxreason.vision.chestx_det import sha256_file

SCOPE = "official_vindr_cxr_1.0.0_test_only"
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC9300612/"
FIGURE_EXCERPT = "only valid PA-view CXRs of adults were retained for labeling"


def validate_provenance(protocol, root):
    root = Path(root)
    amended = protocol.get("dataset_pa_amendment", {})
    if (amended.get("scope") != SCOPE or amended.get("view") != "PA" or
            amended.get("source") != "documented_dataset_release" or
            amended.get("individually_adjudicated") is not False or
            amended.get("user_approved") is not True):
        raise RuntimeError("Explicit approved release-provenance PA amendment required")
    relative = amended.get("provenance_file", "")
    if relative != "dataset_pa_provenance.json":
        raise RuntimeError("Unexpected provenance path")
    path = root / relative
    if sha256_file(path) != protocol["files"].get(relative):
        raise RuntimeError("PA provenance seal drift")
    evidence = json.loads(path.read_text(encoding="utf-8"))
    if (evidence.get("scope") != SCOPE or evidence.get("paper_url") != PAPER or
            evidence.get("figure_2_excerpt") != FIGURE_EXCERPT or evidence.get("dataset_version") != "1.0.0"):
        raise RuntimeError("Source statement does not establish the approved dataset scope")
    ids = protocol["image_ids"]
    if len(ids) != 100 or len(set(ids)) != 100 or any("test/" + image + ".dicom" not in protocol["files"] for image in ids):
        raise RuntimeError("Exactly the original 100 sealed official test images required")
    return sha256_file(path)


def render_source_backed_pa(source, destination, *, protocol, root):
    """No view prediction or DICOM rewriting; reject any explicit conflict."""
    import pydicom
    source = Path(source)
    provenance_hash = validate_provenance(protocol, root)
    if source.stem not in protocol["image_ids"]:
        raise ValueError("Image outside the approved original cohort")
    fingerprint = protocol["files"]["test/" + source.stem + ".dicom"]
    if sha256_file(source) != fingerprint:
        raise RuntimeError("Official test image bytes changed")
    ds = pydicom.dcmread(source, stop_before_pixels=True,
        specific_tags=["ViewPosition", "ViewCodeSequence", "ProjectionEponymousNameCodeSequence"])
    position = str(getattr(ds, "ViewPosition", "")).strip().upper()
    if position and position != "PA":
        raise ValueError("Explicit acquisition view conflicts with documented PA release; retain as input failure")
    if getattr(ds, "ViewCodeSequence", ()) or getattr(ds, "ProjectionEponymousNameCodeSequence", ()):
        raise ValueError("Unexpected per-image view codes require a separate provenance audit")
    # The v5 converter is the unchanged v4 pixel transform without a view claim.
    # No review CSV or adjudication output is read; only the sealed raw DICOM.
    metadata = render_for_review(source, destination)
    metadata.update(view="PA", acquisition_view_source="documented_dataset_release",
        dataset_provenance_sha256=provenance_hash, dicom_view_position=position or "MISSING",
        dicom_viewposition_recovered=False, per_image_view_independently_adjudicated=False,
        view_inferred_from_pixels=False, source_scope=SCOPE)
    return metadata
