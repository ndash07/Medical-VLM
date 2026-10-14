"""Live, label-blind evidence adapter, with unsupported cells explicit.

Bindings: protocol criteria, Inclusion geometry, Ascending-aorta anatomy,
Projection anatomy/calibrated geometry, and conditional rules. No output-table
replay, reference eligibility, or new perceptual support is invented here.
Additional perceptual adapters must be implemented/tested before the full
12-task independent-visual experiment passes its preflight.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from cxreason.path1.experiment_suite import Evidence, digest
from cxreason.path1.evidence_controls import anatomy_option, measurement_option
from cxreason.path1.practical_verifiers import PracticalFinalConsistencyVerifier, parse_mcq_options
from cxreason.path1.protocol_criteria import ProtocolCriterionVerifier, ProtocolRefinedCriterionVerifier, REFINED_PROMPT_ANCHORS, CRITERION_CONCEPTS


class RuntimeEvidence:
    def __init__(self, root: Path, output: Path, device="cuda"):
        self.root, self.output, self.device = root, output, device
        self.config = json.loads((root / "configs/path1_inclusion_frozen_v1.json").read_text(encoding="utf-8"))
        self.segmenter = None
        self.predictions = {}
        self.costs = []
        self.visual = None

    @staticmethod
    def coverage(task):
        anatomy = {"inclusion": "raw_image_independent_inclusion",
                   "projection": "raw_image_independent_projection_pending_live_audit",
                   "ascending_aorta_enlargement": "raw_image_joint_landmark_anatomy_pending_live_audit"}
        measurement = {"inclusion": "raw_image_independent_inclusion",
                       "projection": "raw_image_calibrated_projection_pending_live_audit"}
        return {"criteria": "protocol_semantics", "custom_criteria": "protocol_semantics_if_applicable",
                "bodypart": anatomy.get(task, "adapter_required"),
                "measurement": measurement.get(task, "adapter_required"),
                "final": "conditional_rule_not_independent_perception"}

    def clear_prediction_cache(self):
        self.predictions.clear()
        if self.visual is not None:
            self.visual.clear_prediction_cache()

    def prediction(self, case):
        from cxreason.vision.chestx_det import CHESTX_DET_TARGETS, ChestXDetSegmenter, sha256_file
        image = Path(case.initial.image_paths[0])
        key = sha256_file(image)
        if key in self.predictions:
            return self.predictions[key]
        if self.segmenter is None:
            cache = self.root / "data/models/torchxrayvision"
            weights = cache / "pspnet_chestxray_best_model_4.pth"
            expected = self.config["verifiers"]["independent_segmenter"]["weights_sha256"]
            if not weights.is_file() or sha256_file(weights) != expected:
                raise RuntimeError("Required local tool weights absent/mismatched; downloads are disabled")
            started = time.perf_counter()
            self.segmenter = ChestXDetSegmenter(cache_dir=cache, device=self.device, targets=CHESTX_DET_TARGETS)
            self.costs.append({"phase": "tool_model_load", "seconds": time.perf_counter() - started})
        started = time.perf_counter()
        prediction = self.segmenter.predict(image)
        self.costs.append({"phase": "segmentation", "task": case.task, "dicom": case.dicom, "seconds": time.perf_counter() - started})
        self.predictions[key] = prediction
        return prediction

    def __call__(self, case, turn, history):
        if turn.scorer_stage == "criteria":
            letter, reason = ProtocolCriterionVerifier(case.task).expected_letter(turn)
            concept = CRITERION_CONCEPTS[case.task]
            return Evidence(public={"protocol_concept": {"required": list(concept.required), "any_of": list(concept.any_of), "excluded": list(concept.excluded)}, "mapping_status": reason},
                            expected=(letter,) if letter else None, source="protocol_semantics", available=True)
        if turn.scorer_stage == "custom_criteria" and case.task in REFINED_PROMPT_ANCHORS:
            letter, reason = ProtocolRefinedCriterionVerifier(case.task).expected_letter(turn)
            return Evidence(public={"refinement_anchors": list(REFINED_PROMPT_ANCHORS[case.task]), "mapping_status": reason},
                            expected=(letter,) if letter else None, source="protocol_semantics", available=True)
        if turn.scorer_stage == "final":
            measurement_turn = next(t for t in case.turns if t.scorer_stage == "measurement")
            responses = {row["key"]: row["response"] for row in history}
            verifier = PracticalFinalConsistencyVerifier(task=case.task, initial_question=case.initial.question, measurement_question=measurement_turn.question)
            inference = verifier.infer(responses.get(measurement_turn.key, ""))
            letter = None
            if len(inference.possible_positive) == 1:
                positive = next(iter(inference.possible_positive))
                positive_letter, negative_letter = verifier._final_polarity(turn.question)
                letter = positive_letter if positive else negative_letter
            return Evidence(public={"conditional_rule": inference.reason, "rule_inputs": inference.evidence, "warning": "Consistency with accepted measurement is not independent clinical correctness"},
                            expected=(letter,) if letter else None, source="conditional_protocol_rule", available=bool(inference.possible_positive))
        if case.task == "inclusion" and turn.scorer_stage in {"bodypart", "measurement"}:
            from PIL import Image
            from cxreason.path1.independent_verifiers import independent_inclusion_geometry, score_lung_candidates
            prediction = self.prediction(case)
            started = time.perf_counter()
            anatomy_turn = next(t for t in case.turns if t.scorer_stage == "bodypart")
            overlaps = [vars(row) for row in score_lung_candidates(anatomy_turn, prediction)]
            geometry = independent_inclusion_geometry(prediction)
            margins = geometry.margins if geometry else {}
            thresholds = self.config["verifiers"]["stage3"]["min_visible_margins"]
            certified = sorted(k for k, value in margins.items() if value >= thresholds[k])
            letter = anatomy_option(overlaps, turn.question, self.config["verifiers"]["stage2"]) if turn.scorer_stage == "bodypart" else measurement_option(turn.question, certified)
            mask_path = self.output / "tool_inputs" / f"{case.task}_{case.dicom}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            if not mask_path.is_file():
                Image.fromarray(prediction.project_mask(("Left Lung", "Right Lung"), prediction.original_size).astype("uint8") * 255).save(mask_path)
            self.costs.append({"phase": "geometry_mapping_serialization", "task": case.task, "dicom": case.dicom, "seconds": time.perf_counter() - started})
            public = {"candidate_overlaps": overlaps, "margins": margins, "thresholds": thresholds,
                      "certified_included": certified, "unknown_regions": sorted(set(thresholds) - set(certified)),
                      "crop_box": list(prediction.crop_box), "rule": "Inclusion requires all six regions; unknown does not imply exclusion",
                      "source_image_sha256": prediction.source_sha256, "weights_sha256": prediction.weights_sha256}
            return Evidence(public=public, images=(str(mask_path),), expected=(letter,) if letter else None,
                            source="independent_raw_image_inclusion", available=True)
        if ((case.task == "projection" and turn.scorer_stage in {"bodypart", "measurement"})
                or (case.task == "ascending_aorta_enlargement" and turn.scorer_stage == "bodypart")):
            if self.visual is None:
                from cxreason.path1.runtime_visual_adapters import VisualAdapters
                self.visual = VisualAdapters(self.root, self.output, self.prediction, self.costs, self.device)
            return self.visual(case, turn, history)
        return Evidence(public={"availability": "unsupported", "task_stage": [case.task, turn.scorer_stage],
                                "warning": "No independent perceptual adapter is bound; do not infer absence of disease"})
