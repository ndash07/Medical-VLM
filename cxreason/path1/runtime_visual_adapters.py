"""Independent image-to-evidence bindings, never reference-case replay.

The mapping is intentionally more conservative than retrospective audits:
uncertain distractors, inconsistent accepted anatomy, and ambiguous intervals
prevent direct selection. Binding is not promotion or efficacy validation.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cxreason.path1.experiment_suite import Evidence, digest
from cxreason.path1.practical_verifiers import (
    _normalize, _numeric_interval, _possible_threshold, parse_mcq_options,
    selected_option_letters,
)
from cxreason.vision.chestx_det import sha256_file


def load_locked(root, entry):
    path = (root / entry["path"]).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise RuntimeError(f"Missing/out-of-workspace verifier artifact: {entry['path']}")
    if sha256_file(path) != entry["sha256"]:
        raise RuntimeError(f"Verifier artifact drift: {entry['path']}")
    return path


def certified_panel(question, classifications, required, found=()):
    """Map fully classified public candidates; no correct-output eligibility."""
    options = parse_mcq_options(question)
    found = set(found)
    if not found <= set(required) or any(value is None for value in classifications):
        return None, found, "uncertain_candidate_or_prior_anatomy"
    if any(value not in {*required, "negative"} for value in classifications):
        return None, found, "unexpected_anatomy_class"
    candidate_letters = [chr(ord("a") + i) for i in range(len(classifications))]
    if not set(candidate_letters) <= set(options):
        return None, found, "candidate_option_mismatch"
    positive = {label: [letter for letter, value in zip(candidate_letters, classifications) if value == label]
                for label in required if label not in found}
    if any(len(letters) > 1 for letters in positive.values()):
        return None, found, "duplicate_required_anatomy"
    selected = [letters[0] for letters in positive.values() if letters]
    updated = found | {label for label, letters in positive.items() if letters}
    need = [key for key, text in options.items() if "need new option" in _normalize(text)]
    none = [key for key, text in options.items() if "none of the above" in _normalize(text) or _normalize(text) == "none"]
    if updated != set(required):
        if len(need) == 1:
            selected.append(need[0])
        else:
            return None, found, "incomplete_required_anatomy"
    if not selected and len(none) == 1:
        selected = none
    if not selected:
        return None, found, "empty_selection"
    return tuple(sorted(selected)), updated, "conclusive_public_panel"


def projection_interval_options(question, intervals):
    """Require entire calibrated interval inside one option and stable rule."""
    chosen = []
    for side in ("right", "left"):
        low, high = intervals[side]
        if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high <= 1):
            return None
        # The benchmark explicitly requests rounding to two decimal places.
        rounded = (round(low, 2), round(high, 2))
        matches = []
        for letter, text in parse_mcq_options(question).items():
            interval = _numeric_interval(text)
            if _normalize(text).startswith(side) and interval is not None and interval[0] <= rounded[0] and rounded[1] <= interval[1]:
                matches.append(letter)
        if len(matches) != 1:
            return None
        chosen.append(matches[0])
    possibilities = [_possible_threshold((round(v[0], 2), round(v[1], 2)), .3, "<") for v in intervals.values()]
    # PA iff both sides are below 0.3. AP is certain if one side is not.
    if not (all(values == frozenset({True}) for values in possibilities)
            or any(values == frozenset({False}) for values in possibilities)):
        return None
    return tuple(sorted(chosen))


class VisualAdapters:
    def __init__(self, root, output, prediction, costs, device="cuda"):
        self.root, self.output, self.prediction, self.costs, self.device = root, output, prediction, costs, device
        registry_path = root / "configs/path1_runtime_bindings_v1.json"
        self.registry = json.loads(registry_path.read_text(encoding="utf-8"))
        self.landmark_model = None
        self.matcher = None
        self.landmarks = {}
        self.panels = {}
        self.policies = {}

    def policy(self, task, name):
        key = (task, name)
        if key not in self.policies:
            path = load_locked(self.root, self.registry["bindings"][task]["artifacts"][name])
            self.policies[key] = json.loads(path.read_text(encoding="utf-8"))
        return self.policies[key]

    def clear_prediction_cache(self):
        self.landmarks.clear()
        self.panels.clear()

    def landmark_prediction(self, case):
        image = Path(case.initial.image_paths[0])
        key = sha256_file(image)
        if key in self.landmarks:
            return self.landmarks[key]
        import torch
        import torchxrayvision as xrv
        from scripts.train_path1_ascending_aorta_landmarks_v2 import ReferenceLandmarkModel, TARGET_NAMES
        entry = self.registry["bindings"][case.task]["artifacts"]
        if self.landmark_model is None:
            begun = time.perf_counter()
            summary = self.policy(case.task, "training_summary")
            checkpoint_path = load_locked(self.root, entry["landmark_checkpoint"])
            pretrained_path = load_locked(self.root, self.registry["segmenter_weights"])
            if sha256_file(checkpoint_path) != summary["best_model_sha256"]:
                raise RuntimeError("Landmark checkpoint does not match its training summary")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if tuple(checkpoint["target_names"]) != TARGET_NAMES or checkpoint["manifest_sha256"] != summary["manifest_sha256"]:
                raise RuntimeError("Landmark target/manifest drift")
            if checkpoint["pretrained_sha256"] != sha256_file(pretrained_path):
                raise RuntimeError("Landmark pretrained weights drift")
            self.landmark_model = ReferenceLandmarkModel.build(pretrained_path.parent)
            self.landmark_model.load_state_dict(checkpoint["state_dict"], strict=True)
            self.landmark_model.to(self.device).eval()
            self.costs.append({"phase": "landmark_model_load", "task": case.task, "seconds": time.perf_counter() - begun})
        begun = time.perf_counter()
        image_tensor = torch.from_numpy(xrv.utils.load_image(str(image)).astype(np.float32, copy=False)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            values = self.landmark_model(image_tensor)[0].cpu().numpy()
        result = {name: float(value) for name, value in zip(TARGET_NAMES, values)}
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in result.values()):
            raise RuntimeError("Invalid live landmark prediction")
        self.landmarks[key] = result
        self.costs.append({"phase": "landmark_inference", "task": case.task, "dicom": case.dicom, "seconds": time.perf_counter() - begun})
        return result

    def classify(self, case, turn):
        prediction = self.prediction(case)
        key = digest([case.task, turn.question, [sha256_file(Path(path)) for path in turn.image_paths], prediction.source_sha256])
        if key in self.panels:
            return self.panels[key]
        begun = time.perf_counter()
        if case.task == "projection":
            from cxreason.path1.independent_verifiers import IndependentProjectionBodypartVerifier, score_projection_candidates
            policy = self.policy(case.task, "anatomy_policy")
            verifier = IndependentProjectionBodypartVerifier(prediction=prediction,
                **{name: policy[name] for name in ("min_dice", "max_negative_dice", "min_class_margin")})
            scores = score_projection_candidates(turn, prediction)
            result = {"candidate_overlaps": [asdict(row) for row in scores], "classifications": [verifier._classify(row) for row in scores]}
        elif case.task == "ascending_aorta_enlargement":
            import joblib
            from cxreason.path1.ascending_aorta_verifiers import LABELS, reference_line_features, selective_label
            from cxreason.path1.generic_stage2_verifier import CHESTX_DET_TARGETS, candidate_feature_vector
            from cxreason.path1.independent_verifiers import extract_red_overlay_mask
            policy = self.policy(case.task, "anatomy_policy")
            if self.matcher is None:
                model_path = load_locked(self.root, self.registry["bindings"][case.task]["artifacts"]["matcher"])
                if sha256_file(model_path) != policy["model_sha256"]:
                    raise RuntimeError("Ascending-aorta matcher mismatch")
                self.matcher = joblib.load(model_path)
            landmarks = self.landmark_prediction(case)
            probabilities, labels = [], []
            for path in turn.image_paths:
                overlay = extract_red_overlay_mask(Path(path))
                if overlay is None:
                    probabilities.append(None)
                    labels.append(None)
                    continue
                height, width = overlay.shape
                masks = {target: prediction.project_mask(target, (width, height)) for target in CHESTX_DET_TARGETS}
                features = (*candidate_feature_vector(overlay, masks), *reference_line_features(overlay, landmarks))
                vector = self.matcher.predict_proba(np.asarray([features]))[0, [list(self.matcher.classes_).index(label) for label in LABELS]]
                probabilities.append({label: float(value) for label, value in zip(LABELS, vector)})
                labels.append(selective_label(vector, confidence=policy["confidence"], margin=policy["margin"]))
            result = {"landmarks_normalized": landmarks, "probabilities": probabilities, "classifications": labels,
                      "confidence_threshold": policy["confidence"], "margin_threshold": policy["margin"],
                      "warning": "Independent prediction checks public benchmark candidate geometry; candidate construction is benchmark-linked"}
        else:
            raise ValueError("Unbound visual task")
        result.update(source_image_sha256=prediction.source_sha256, weights_sha256=prediction.weights_sha256,
                      annotation_lineage=self.registry["bindings"][case.task]["annotation_lineage"])
        self.panels[key] = result
        self.costs.append({"phase": "candidate_classification", "task": case.task, "dicom": case.dicom, "key": turn.key,
                           "seconds": time.perf_counter() - begun, "nested_timer_not_additive": case.task == "ascending_aorta_enlargement"})
        return result

    def anatomy_prefix(self, case, turn, history):
        required = ("lung", "scapula") if case.task == "projection" else ("ascending_aorta", "borderline")
        found = set()
        rows = {row["key"]: row for row in history}
        for prior in case.turns:
            if prior.key == turn.key:
                break
            if prior.scorer_stage != "bodypart":
                continue
            row = rows.get(prior.key)
            if row is None or row.get("stage_question", row["question"]) != prior.question or tuple(row.get("stage_images", row["images"])) != prior.image_paths:
                return found, "missing_or_incompatible_anatomy_history"
            evidence = self.classify(case, prior)
            expected, updated, reason = certified_panel(prior.question, evidence["classifications"], required, found)
            selected = selected_option_letters(prior.question, row["response"])
            if expected is None or set(selected) != set(expected):
                return found, "accepted_anatomy_not_independently_certified"
            found = updated
        return found, None

    def mask_images(self, case):
        from PIL import Image
        prediction = self.prediction(case)
        targets = ("Left Lung", "Right Lung", "Left Scapula", "Right Scapula") if case.task == "projection" else ("Heart", "Weasand", "Aorta")
        paths = []
        for target in targets:
            path = self.output / "tool_inputs" / f"{case.task}_{prediction.source_sha256}_{target.replace(' ', '_')}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                Image.fromarray(prediction.project_mask(target, prediction.original_size).astype("uint8") * 255).save(path)
            paths.append(str(path))
        return tuple(paths)

    def __call__(self, case, turn, history):
        begun = time.perf_counter()
        required = ("lung", "scapula") if case.task == "projection" else ("ascending_aorta", "borderline")
        found, error = self.anatomy_prefix(case, turn, history)
        if turn.scorer_stage == "bodypart":
            public = dict(self.classify(case, turn))
            selected, _, status = certified_panel(turn.question, public["classifications"], required, found)
            public.update(accepted_anatomy_classes=sorted(found), mapping_status=error or status)
            evidence = Evidence(public=public, images=self.mask_images(case), expected=None if error else selected,
                                source=f"live_independent_{case.task}_anatomy", available=True)
        elif turn.scorer_stage == "measurement" and case.task == "projection":
            from cxreason.path1.independent_verifiers import IndependentProjectionMeasurementVerifier
            verifier = IndependentProjectionMeasurementVerifier(prediction=self.prediction(case), measurement_question=turn.question,
                side_policies=self.policy(case.task, "measurement_policy")["side_policies"])
            geometry = verifier.geometry()
            intervals = {side: verifier.plausible_interval(side, getattr(geometry, f"{side}_ratio")) for side in ("right", "left")} if geometry else {}
            selected = projection_interval_options(turn.question, intervals) if intervals else None
            compatible = error is None and found == set(required)
            public = {"raw_geometry": asdict(geometry) if geometry else None, "calibrated_intervals": intervals,
                      "rounding_decimal_places": 2, "clinical_threshold": .3,
                      "mapping_status": error or ("conclusive" if selected and compatible else "ambiguous_interval_or_incomplete_anatomy"),
                      "warning": "Wide externally calibrated intervals may support evidence without any direct option selection"}
            evidence = Evidence(public=public, images=self.mask_images(case), expected=selected if compatible else None,
                                source="live_independent_projection_measurement", available=geometry is not None)
        else:
            raise ValueError("Unsupported visual cell")
        self.costs.append({"phase": "visual_adapter_inclusive", "task": case.task, "key": turn.key,
                           "seconds": time.perf_counter() - begun, "nested_timer_not_additive": True})
        evidence.validate(turn)
        return evidence
