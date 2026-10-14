import copy
import json
from types import SimpleNamespace

import pytest

from cxreason.path1.evidence_controls import CallBudget
from cxreason.path1.experiment_suite import Evidence, PublicCase, PublicStage, audit_cohort, option_plurality, run_trace
from cxreason.path1.semantic_counterfactuals import build_pair, compute, detect, deterministic_repair, gated_vlm_repair, refresh_hashes

QUESTION = "Choose: (a) First (b) Second"


def case():
    return PublicCase("inclusion", "example", "p12345", PublicStage("init", "init", QUESTION, ()),
                      (PublicStage("bodypart_0", "bodypart", QUESTION, ()), PublicStage("measurement", "measurement", QUESTION, ()), PublicStage("final", "final", QUESTION, ())))


def generation(case, turn, query, images, history, sample, sampled):
    return {"response": "FINAL ANSWER: (a) First", "history": copy.deepcopy(history), "input_tokens": 1, "output_tokens": 1}


def provider(case, turn, history):
    return Evidence(public={"measurements": [1, 2]}, expected=("b",), source="fixture_only", available=True)


def test_public_input_rejects_embedded_answers():
    with pytest.raises(ValueError):
        PublicCase.from_dict({"task": "inclusion", "answer": "a"})
    with pytest.raises(ValueError):
        Evidence(public={"nested": {"reference_answer": "a"}}).validate(case().turns[0])


def test_native_and_blind_controls_never_query_tools():
    def forbidden(*args):
        raise AssertionError("Native must not query external evidence")
    for arm in ("native", "retry_only", "sampled_plurality", "suffix_restart"):
        result = run_trace(case=case(), arm=arm, prefix=[], generate=generation, provider=forbidden, budget=CallBudget(None))
        assert result["complete_suffix"]


def test_tools_only_abstains_without_filling_unknown_states():
    def forbidden(*args):
        raise AssertionError("Tools-only must not generate")
    result = run_trace(case=case(), arm="tools_only", prefix=[], generate=forbidden, provider=lambda *args: Evidence(), budget=CallBudget(0))
    assert not result["complete_suffix"]
    assert result["stop_reason"] == "unsupported_or_inconclusive_evidence"
    assert not result["calls"]


def test_changed_full_text_prefix_prevents_reusing_suffix():
    native = run_trace(case=case(), arm="native", prefix=[], generate=generation, provider=provider, budget=CallBudget(None))
    result = run_trace(case=case(), arm="selective_tool", prefix=[], generate=generation,
                       provider=lambda c, t, h: provider(c, t, h) if t.key.startswith("bodypart") else Evidence(),
                       budget=CallBudget(1), baseline=native)
    assert result["incremental_calls"] == 1
    assert not result["complete_suffix"]
    assert result["calls"][0]["history"][0]["response"].endswith("Second")


def test_evidence_prompt_withholds_controller_option():
    result = run_trace(case=case(), arm="vlm_plus_evidence", prefix=[], generate=generation, provider=provider, budget=CallBudget(None))
    assert result["incremental_calls"] == 3
    assert all(row["response"].endswith("First") for row in result["outputs"])
    assert "independently computed" in result["calls"][1]["history"][0]["question"]
    assert result["calls"][1]["history"][0]["stage_question"] == case().turns[0].question


def test_plurality_handles_complete_multiselect_ballots():
    question = "Choose: (a) First (b) Second (c) Third"
    responses = ["FINAL ANSWER: (a), (b)", "FINAL ANSWER: (c)", "FINAL ANSWER: (a), (b)"]
    assert option_plurality(question, responses) == responses[0]


def reviewed_record():
    trace = {"operator": "ratio", "candidates": {"a": {"components": [10, 20]}, "b": {"components": [12, 20]}, "c": {"components": [14, 20]}},
             "anatomy": "a", "measurement": {"components": [10, 20], "value": .5},
             "rule": {"threshold": .55, "operator": ">"}, "decision": False,
             "value_bounds": [0, 1], "tolerance": .001,
             "image_evidence": {"candidate_support": {"a": .9, "b": .1, "c": .9}, "support_threshold": .8}}
    return {"task": "cardiomegaly", "dicom": "fixture_only", "adjudicator_ids": ["fixture"],
            "realism_review": {"approved": True}, "trace": trace}


@pytest.mark.parametrize("family", ["anatomy", "measurement", "clinical_rule", "cross_stage_semantic"])
def test_matched_corruptions_and_structured_repair(family):
    record = reviewed_record()
    if family == "anatomy":
        record["trace"]["image_evidence"]["candidate_support"]["c"] = .1
    before = copy.deepcopy(record)
    pair = build_pair(record, family, "small")
    assert record == before
    assert not any(detect(pair["clean"]).values())
    assert any(detect(pair["corrupt"]).values())
    restored = deterministic_repair(pair["corrupt"])
    assert restored["anatomy"] == pair["clean"]["anatomy"]
    assert restored["measurement"] == pair["clean"]["measurement"]
    assert restored["decision"] == pair["clean"]["decision"]


def test_anatomy_repair_abstains_on_multiple_supported_alternatives():
    pair = build_pair(reviewed_record(), "anatomy", "small")
    assert detect(pair["corrupt"])["anatomy"]
    assert deterministic_repair(pair["corrupt"]) is None


def test_semantic_error_has_current_hash_and_valid_local_arithmetic():
    corrupt = build_pair(reviewed_record(), "cross_stage_semantic", "moderate")["corrupt"]
    flags = detect(corrupt)
    assert not flags["stale_hash"] and not flags["arithmetic"] and not flags["clinical_rule"] and not flags["anatomy"]
    assert flags["semantic_dependency"]
    assert not any(detect(corrupt, semantic_audit=False).values())


def test_unreviewed_case_cannot_create_realistic_bank():
    record = reviewed_record()
    record["realism_review"]["approved"] = False
    with pytest.raises(ValueError, match="approval"):
        build_pair(record, "measurement", "small")


def test_local_vlm_repair_charges_children_and_abstains_on_exhaustion():
    trace = build_pair(reviewed_record(), "anatomy", "small")["corrupt"]
    values = {"anatomy": "a", "measurement": {"components": [10, 20], "value": .5}, "decision": False}
    def generate(field, prompt, history):
        assert "family" not in prompt and "clean_reference" not in prompt
        return {"response": json.dumps({field: values[field]}), "input_tokens": 1, "output_tokens": 1}
    limited = gated_vlm_repair(trace, generate, CallBudget(1))
    assert len(limited["calls"]) == 1 and not limited["complete"] and limited["trace"] is None
    full = gated_vlm_repair(trace, generate, CallBudget(3))
    assert len(full["calls"]) == 3 and full["complete"]
    assert full["trace"]["anatomy"] == "a"


def test_intake_requires_independent_annotations_and_patient_disjointness():
    from dataclasses import asdict
    rows = [asdict(case())]
    inspected = [{"task": "inclusion", "dicom": "different", "patient_id": "p12345", "image_sha256": []}]
    report = audit_cohort(rows, inspected, confirmatory=True, target_tasks=["inclusion"], require_annotations=True, annotation_rows=[])
    assert report["status"] == "FAIL"
    assert "previously_inspected_patient_or_case" in report["problems"]
    assert any("incomplete_independent_adjudication" in problem for problem in report["problems"])


def test_numeric_operators_reject_degenerate_geometry():
    assert compute("angle", [1, 0, 0, 0, 0, 1]) == pytest.approx(90)
    with pytest.raises(ValueError):
        compute("ratio", [10, 0])


def test_detector_rejects_nonfinite_or_private_inputs():
    record = reviewed_record()
    record["trace"]["measurement"]["value"] = float("nan")
    with pytest.raises(ValueError):
        detect(record["trace"])
    record = reviewed_record()
    record["trace"]["reference_answer"] = "a"
    with pytest.raises(ValueError, match="private"):
        detect(record["trace"])
