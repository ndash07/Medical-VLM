"""Versioned, diagnosis-blind acquisition-view review; never infer PA/AP."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from PIL import Image

from cxreason.path1.vindr_input_adapter_v4 import normalize_pixels
from cxreason.vision.chestx_det import sha256_file

ORDER_DOMAIN = "vindr-view-review-v5:review-order:"
FIELDS = ("review_id", "image_sha256", "view", "confidence", "reviewer_id",
          "qualification", "reviewed_utc", "basis", "attest_blinded", "attest_qualified")
QUALIFICATIONS = {"radiologist", "radiographer", "acquisition_trained"}
BASES = {"visible_acquisition_marker", "acquisition_record", "expert_visual_assessment", "uncertain"}
HEADER_TAGS = ("ViewPosition", "ViewCodeSequence", "ProjectionEponymousNameCodeSequence")
RENDER_TAGS = ("NumberOfFrames", "SamplesPerPixel", "Rows", "Columns", "PhotometricInterpretation",
               "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation", "PixelData",
               "RescaleSlope", "RescaleIntercept", "ModalityLUTSequence", "WindowCenter",
               "WindowWidth", "VOILUTSequence", "VOILUTFunction", "PixelPaddingValue",
               "PixelPaddingRangeLimit")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify(base, files):
    base = Path(base).resolve()
    for relative, fingerprint in files.items():
        path = (base / relative).resolve()
        if not path.is_relative_to(base) or sha256_file(path) != fingerprint:
            raise RuntimeError("Review seal drift: " + relative)


def inspect_view_headers(source):
    """Audit only structured view tags; no free-text descriptions or patient IDs."""
    import pydicom
    ds = pydicom.dcmread(source, stop_before_pixels=True, specific_tags=list(HEADER_TAGS))
    position = str(getattr(ds, "ViewPosition", "")).strip().upper()
    result = {"ViewPosition": position if position in {"PA", "AP"} else
              ("MISSING" if not position else "OTHER_UNRESOLVED")}
    for keyword in HEADER_TAGS[1:]:
        # Codes are inventory only. No automatic clinical/view mapping is applied.
        result[keyword] = [{"scheme": str(getattr(item, "CodingSchemeDesignator", "")),
                           "code": str(getattr(item, "CodeValue", ""))}
                          for item in getattr(ds, keyword, ())]
    return result


def render_for_review(source, destination):
    """Same v4 pixel transform, but no view assertion; output is review-only."""
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut
    ds = pydicom.dcmread(source, specific_tags=list(RENDER_TAGS))
    if int(getattr(ds, "NumberOfFrames", 1)) != 1 or int(ds.SamplesPerPixel) != 1:
        raise ValueError("Only single-frame monochrome DICOM supported")
    values = apply_voi_lut(apply_modality_lut(ds.pixel_array, ds), ds, index=0, prefer_lut=True)
    image = normalize_pixels(values, str(ds.PhotometricInterpretation))
    destination = Path(destination)
    if destination.exists():
        raise RuntimeError("Refusing to overwrite a review image")
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(destination, format="PNG")
    return {"source_dicom_sha256": sha256_file(source), "rendered_sha256": sha256_file(destination),
            "size": [image.shape[1], image.shape[0]], "patient_identifier_recorded": False,
            "view_not_inferred": True}


def review_order(ids):
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"[0-9a-f]{32}", item) for item in ids):
        raise ValueError("Unique source image IDs required")
    return sorted(ids, key=lambda item: hashlib.sha256((ORDER_DOMAIN + item).encode()).hexdigest())


def validate_rows(csv_path, bindings, *, prepared_utc):
    """Require complete, attributable human review; uncertain never becomes PA."""
    prepared = datetime.fromisoformat(prepared_utc)
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected review CSV columns")
        rows = list(reader)
    if len(rows) != len(bindings):
        raise ValueError("Every original case needs exactly one review row")
    seen, views = set(), {}
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed review CSV row")
        key = row["review_id"]
        if key not in bindings or key in seen:
            raise ValueError("Unknown or duplicate review ID")
        seen.add(key)
        binding = bindings[key]
        if row["image_sha256"] != binding["rendered_sha256"]:
            raise ValueError("Reviewed image fingerprint mismatch")
        if (row["view"] not in {"PA", "AP", "UNCERTAIN"} or
                row["confidence"] not in {"high", "medium", "low"} or
                row["qualification"] not in QUALIFICATIONS or row["basis"] not in BASES or
                not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", row["reviewer_id"])):
            raise ValueError("Missing or invalid qualified view review")
        if row["attest_blinded"] != "yes" or row["attest_qualified"] != "yes":
            raise ValueError("Blinding and qualification attestations required")
        stamp = datetime.fromisoformat(row["reviewed_utc"].replace("Z", "+00:00"))
        if stamp.tzinfo is None or stamp < prepared or stamp > datetime.now(timezone.utc):
            raise ValueError("Invalid or pre-packet review timestamp")
        if row["view"] != "UNCERTAIN" and row["basis"] == "uncertain":
            raise ValueError("An uncertain basis cannot establish PA/AP")
        accepted = row["view"] if row["view"] in {"PA", "AP"} and row["confidence"] == "high" else None
        if accepted is not None and binding.get("render_error"):
            raise ValueError("A failed review render cannot establish a view")
        views[binding["image_id"]] = {"review_id": key, "view": accepted,
            "reviewed_view": row["view"], "confidence": row["confidence"],
            "reviewer_id": row["reviewer_id"], "qualification": row["qualification"],
            "basis": row["basis"], "reviewed_utc": row["reviewed_utc"],
            "source_dicom_sha256": binding["source_dicom_sha256"],
            "rendered_sha256": binding["rendered_sha256"],
            "acquisition_view_source": "blinded_human_review_not_original_scanner_metadata",
            "self_attested_qualified_and_blinded": True}
    return views


def finalize(packet_root, csv_path):
    """Seal review data only; cannot launch or score the external experiment."""
    packet_root, csv_path = Path(packet_root), Path(csv_path)
    seal = read(packet_root / "packet_seal.json")
    verify(packet_root, seal["files"])
    protocol = read(packet_root / "amendment_protocol.json")
    bindings = read(packet_root / "operator_private/source_bindings.json")
    views = validate_rows(csv_path, bindings, prepared_utc=protocol["created_utc"])
    if not any(row["view"] is not None for row in views.values()):
        raise RuntimeError("No resolved acquisition views; inference remains blocked")
    output = packet_root / "finalized"
    if output.exists():
        raise RuntimeError("Review already finalized; a new version is required")
    output.mkdir()
    # Normalized approved input data, not diagnoses or evaluation labels.
    write(output / "acquisition_views.json", {"created_utc": now(), "views": views,
        "all_original_images_retained": True, "uncertain_or_nonhigh_views_remain_unresolved": True,
        "diagnostic_labels_or_model_outputs_used": False,
        "review_csv_sha256": sha256_file(csv_path),
        "packet_seal_sha256": sha256_file(packet_root / "packet_seal.json")})
    with (output / "submitted_review.csv").open("x", encoding="utf-8", newline="") as stream:
        # Normalize newlines/BOM while preserving every submitted field value.
        with csv_path.open(encoding="utf-8-sig", newline="") as original:
            rows = list(csv.DictReader(original))
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write(output / "review_seal.json", {"created_utc": now(),
        "files": {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()},
        "packet_seal_sha256": sha256_file(packet_root / "packet_seal.json"),
        "protocol_sha256": sha256_file(packet_root / "amendment_protocol.json"),
        "resolved_count": sum(row["view"] is not None for row in views.values()),
        "total_count": len(views), "medgemma_inference_started": False})
    return read(output / "review_seal.json")


def load_finalized_views(packet_root, *, expected_packet_sha256, expected_review_sha256):
    """Integrity gate for a future v5 executor; no unsigned/partial view map."""
    packet_root = Path(packet_root)
    if sha256_file(packet_root / "packet_seal.json") != expected_packet_sha256:
        raise RuntimeError("Unexpected review packet")
    packet = read(packet_root / "packet_seal.json")
    verify(packet_root, packet["files"])
    seal_path = packet_root / "finalized/review_seal.json"
    if sha256_file(seal_path) != expected_review_sha256:
        raise RuntimeError("Unexpected acquisition review seal")
    seal = read(seal_path)
    if seal["packet_seal_sha256"] != expected_packet_sha256:
        raise RuntimeError("Review belongs to a different packet")
    verify(packet_root / "finalized", seal["files"])
    return read(packet_root / "finalized/acquisition_views.json")["views"]


def render_reviewed_dicom(source, destination, *, views):
    """Approved reviewed PA/AP only; same transform and pixel hash as packet."""
    source = Path(source)
    review = views.get(source.stem)
    if review is None or review["view"] not in {"PA", "AP"}:
        raise ValueError("Unresolved reviewed view; retain original case as adapter failure")
    if sha256_file(source) != review["source_dicom_sha256"]:
        raise RuntimeError("Reviewed source DICOM changed")
    metadata = render_for_review(source, destination)
    if metadata["rendered_sha256"] != review["rendered_sha256"]:
        raise RuntimeError("Execution pixels differ from reviewed pixels")
    metadata.update(view=review["view"], review_id=review["review_id"],
                    acquisition_view_source=review["acquisition_view_source"])
    return metadata
