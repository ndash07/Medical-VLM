"""Opt-in Cardiomegaly binding; no reference answers or old action-table replay.

The v5 policies/weights are unchanged. Accepted-prefix certification and the E1
conditional final rule are execution amendments, not retrospective promotion.
Raw heart/lung spans must not be described as measured inner-thoracic CTR.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path

from cxreason.calibration.cardiothoracic import intervals_overlap
from cxreason.path1.cardiomegaly_verifiers import (
    IndependentCardiomegalyBodypartVerifier, score_cardiomegaly_candidates,
)
from cxreason.path1.experiment_evidence import RuntimeEvidence
from cxreason.path1.experiment_suite import Evidence, digest
from cxreason.path1.independent_verifiers import independent_cardiothoracic_geometry
from cxreason.path1.practical_verifiers import (
    _numeric_interval, parse_mcq_options, selected_option_letters,
)
from cxreason.path1.runtime_visual_adapters import certified_panel, load_locked
from cxreason.vision.chestx_det import ChestXDetSegmenter, sha256_file

REQUIRED = ("heart", "thoracic_width")
TARGETS = ("Left Lung", "Right Lung", "Heart")
CONFIG = "configs/path1_cardiomegaly_runtime_bindings_v1.json"


def view_from_prompt(question):
    views = set(re.findall(r"\b(AP|PA)\s*\(", question))
    return next(iter(views)) if len(views) == 1 else None


def ctr_selection(question, view, baseline, landmark, policy):
    """Unchanged v5 PA dual-estimator/unique-overlap operator, without labels."""
    public = {"view": view, "warning": "Predicted heart/lung-span proxies, not independently measured inner-thoracic CTR",
              "calibration": {name: policy[name] for name in (
                  "intercept", "baseline_coefficient", "landmark_coefficient",
                  "residual_low", "residual_high", "max_raw_disagreement")},
              "option_mapping": "unique_overlap_without_additional_padding"}
    if view not in policy["views"]:
        public["mapping_status"] = "unsupported_or_unknown_view"
        return None, public
    geometries = [independent_cardiothoracic_geometry(pred) for pred in (baseline, landmark)]
    if any(geometry is None for geometry in geometries):
        public["mapping_status"] = "invalid_or_horizontally_cropped_geometry"
        return None, public
    base, land = geometries
    estimate = (policy["intercept"] + policy["baseline_coefficient"] * base.raw_ctr
                + policy["landmark_coefficient"] * land.raw_ctr)
    plausible = (estimate + policy["residual_low"], estimate + policy["residual_high"])
    disagreement = abs(base.raw_ctr - land.raw_ctr)
    public.update(raw_geometry_baseline=asdict(base), raw_geometry_landmark=asdict(land),
                  estimator_disagreement=disagreement, calibrated_estimate=estimate,
                  calibrated_interval=list(plausible))
    if not all(math.isfinite(value) for value in (*plausible, disagreement)) or not 0 <= plausible[0] <= plausible[1] <= 1:
        public["mapping_status"] = "invalid_calibrated_interval"
        return None, public
    if disagreement > policy["max_raw_disagreement"]:
        public["mapping_status"] = "estimator_disagreement"
        return None, public
    matching = [letter for letter, text in parse_mcq_options(question).items()
                if (interval := _numeric_interval(text)) is not None and intervals_overlap(plausible, interval)]
    public["mapping_status"] = "unique_interval_overlap" if len(matching) == 1 else "ambiguous_or_missing_interval_overlap"
    return (tuple(matching) if len(matching) == 1 else None), public


class CardiomegalyRuntimeEvidence(RuntimeEvidence):
    """Separate provider; original RuntimeEvidence and original studies unchanged.

    prediction_pair is for sealed development prediction pools/tests. It must
    return baseline, landmark predictions, which are checked against the actual
    public source image and pinned checkpoints before any panel is classified.
    """
    def __init__(self, root, output, device="cuda", *, prediction_pair=None):
        super().__init__(Path(root), Path(output), device)
        self.binding = json.loads((self.root / CONFIG).read_text(encoding="utf-8"))
        entries = self.binding["artifacts"]
        self.artifact_paths = {name: load_locked(self.root, entry) for name, entry in entries.items()}
        self.anatomy_policy = json.loads(self.artifact_paths["anatomy_policy"].read_text(encoding="utf-8"))
        self.measurement_policy = json.loads(self.artifact_paths["measurement_policy"].read_text(encoding="utf-8"))
        if (self.anatomy_policy["independent_weights_sha256"] != entries["landmark_weights"]["sha256"]
                or self.measurement_policy["baseline_weights_sha256"] != entries["baseline_weights"]["sha256"]
                or self.measurement_policy["landmark_weights_sha256"] != entries["landmark_weights"]["sha256"]):
            raise RuntimeError("Cardiomegaly policy/checkpoint lineage mismatch")
        self.pair_loader = prediction_pair
        self.cardio_models, self.cardio_predictions, self.cardio_panels = {}, {}, {}

    @staticmethod
    def coverage(task):
        result = RuntimeEvidence.coverage(task)
        if task == "cardiomegaly":
            result.update(bodypart="v5_landmark_candidate_binding_pending_live_audit",
                          measurement="v5_pa_dual_calibrated_proxy_pending_live_audit")
        return result

    def clear_prediction_cache(self):
        super().clear_prediction_cache()
        self.cardio_predictions.clear()
        self.cardio_panels.clear()

    def prediction_pair(self, case):
        if case.task != "cardiomegaly" or len(case.initial.image_paths) != 1:
            raise ValueError("Cardiomegaly requires one public original radiograph")
        image = Path(case.initial.image_paths[0])
        source = sha256_file(image)
        if source not in self.cardio_predictions:
            if self.pair_loader is not None:
                pair = tuple(self.pair_loader(case))
            else:
                pair = []
                for name in ("baseline_weights", "landmark_weights"):
                    if name not in self.cardio_models:
                        started = time.perf_counter()
                        model = ChestXDetSegmenter(cache_dir=self.artifact_paths["baseline_weights"].parent,
                            device=self.device, targets=TARGETS,
                            checkpoint_path=self.artifact_paths[name] if name == "landmark_weights" else None)
                        if model.weights_sha256 != self.binding["artifacts"][name]["sha256"]:
                            raise RuntimeError("Loaded Cardiomegaly weights drift")
                        self.cardio_models[name] = model
                        self.costs.append({"phase": "cardio_model_load", "model": name, "seconds": time.perf_counter() - started})
                    started = time.perf_counter()
                    pair.append(self.cardio_models[name].predict(image))
                    self.costs.append({"phase": "cardio_segmentation", "model": name,
                                       "dicom": case.dicom, "seconds": time.perf_counter() - started})
                pair = tuple(pair)
            if len(pair) != 2:
                raise RuntimeError("Missing Cardiomegaly prediction pair")
            from PIL import Image
            with Image.open(image) as original:
                size = original.size
            for pred, name in zip(pair, ("baseline_weights", "landmark_weights")):
                if (pred.source_sha256 != source or pred.weights_sha256 != self.binding["artifacts"][name]["sha256"]
                        or pred.original_size != size or pred.logit_threshold != 0.0 or not set(TARGETS) <= set(pred.masks)):
                    raise RuntimeError("Cardiomegaly prediction provenance/threshold/shape mismatch")
            if pair[0].crop_box != pair[1].crop_box or pair[0].model_size != pair[1].model_size:
                raise RuntimeError("Cardiomegaly prediction frames disagree")
            self.cardio_predictions[source] = pair
        return self.cardio_predictions[source]

    def classify(self, case, turn):
        # The anatomy policy was fitted on the landmark checkpoint, NOT baseline.
        prediction = self.prediction_pair(case)[1]
        key = digest([turn.question, [sha256_file(Path(p)) for p in turn.image_paths], prediction.source_sha256])
        if key not in self.cardio_panels:
            verifier = IndependentCardiomegalyBodypartVerifier(prediction=prediction,
                **{name: self.anatomy_policy[name] for name in (
                    "min_heart_dice", "min_thoracic_span_iou",
                    "max_negative_heart_dice", "max_negative_thoracic_span_iou")})
            scores = score_cardiomegaly_candidates(turn, prediction)
            self.cardio_panels[key] = {
                "candidate_overlaps": [asdict(row) for row in scores],
                "classifications": [verifier._classify(row) if row.overlay_fraction > 0 else None for row in scores],
                "source_image_sha256": prediction.source_sha256, "weights_sha256": prediction.weights_sha256,
                "annotation_lineage": "public benchmark candidate overlays; separate predicted evidence"}
        return self.cardio_panels[key]

    def anatomy_prefix(self, case, turn, history):
        found = set()
        rows = {row["key"]: row for row in history}
        if len(rows) != len(history):
            return found, "duplicate_accepted_history_key"
        for prior in case.turns:
            if prior.key == turn.key:
                break
            if prior.scorer_stage != "bodypart":
                continue
            row = rows.get(prior.key)
            if (row is None or row.get("stage_question", row.get("question")) != prior.question
                    or tuple(row.get("stage_images", row.get("images", ()))) != prior.image_paths):
                return found, "missing_or_incompatible_anatomy_history"
            letters, updated, _ = certified_panel(prior.question, self.classify(case, prior)["classifications"], REQUIRED, found)
            selected = selected_option_letters(prior.question, row["response"])
            if letters is None or set(selected) != set(letters):
                return found, "accepted_anatomy_not_independently_certified"
            found = updated
        return found, None

    def mask_images(self, case):
        from PIL import Image
        paths = []
        for prediction in self.prediction_pair(case):
            for target in TARGETS:
                path = self.output / "tool_inputs" / f"cardio_{prediction.source_sha256}_{prediction.weights_sha256}_{target.replace(' ', '_')}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                pixels = prediction.project_mask(target, prediction.original_size).astype("uint8") * 255
                # Reproduce from verified predictions, never trust an unsealed PNG.
                Image.fromarray(pixels).save(path)
                paths.append(str(path))
        return tuple(paths)

    def __call__(self, case, turn, history):
        if case.task != "cardiomegaly" or turn.scorer_stage not in {"bodypart", "measurement"}:
            return super().__call__(case, turn, history)
        started = time.perf_counter()
        found, error = self.anatomy_prefix(case, turn, history)
        if turn.scorer_stage == "bodypart":
            public = dict(self.classify(case, turn))
            letters, _, status = certified_panel(turn.question, public["classifications"], REQUIRED, found)
            public.update(accepted_anatomy_classes=sorted(found), mapping_status=error or status)
            evidence = Evidence(public=public, images=self.mask_images(case), expected=None if error else letters,
                                source="cardiomegaly_v5_predicted_anatomy", available=True)
        else:
            pair = self.prediction_pair(case)
            letters, public = ctr_selection(turn.question, view_from_prompt(case.initial.question), *pair, self.measurement_policy)
            compatible = error is None and found == set(REQUIRED)
            public.update(accepted_anatomy_classes=sorted(found), anatomy_status=error or ("complete" if compatible else "incomplete"),
                          source_image_sha256=pair[0].source_sha256,
                          prediction_weights_sha256=[pred.weights_sha256 for pred in pair])
            evidence = Evidence(public=public, images=self.mask_images(case), expected=letters if compatible else None,
                                source="cardiomegaly_v5_dual_calibrated_proxy",
                                available="calibrated_interval" in public)
        evidence.validate(turn)
        self.costs.append({"phase": "cardio_binding_inclusive", "dicom": case.dicom, "key": turn.key,
                           "seconds": time.perf_counter() - started, "nested_timer_not_additive": True})
        return evidence
