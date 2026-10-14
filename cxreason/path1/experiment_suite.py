"""Task-agnostic answer-blind experiments; no reference fields in runtime types.

Evidence providers must recompute from public inputs and the accepted history,
not retrieve correctly scored case outputs. This engine never scores or stops
on correctness. Scoring is a separate, sealed-output workflow.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from cxreason.path1.evidence_controls import CallBudget, Exhausted
from cxreason.path1.practical_verifiers import parse_mcq_options, selected_option_letters

ARMS = ("native", "retry_only", "sampled_plurality", "tools_only", "vlm_plus_evidence", "always_tool", "selective_tool", "suffix_restart")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class PublicStage:
    key: str
    scorer_stage: str
    question: str
    image_paths: tuple[str, ...]


@dataclass(frozen=True)
class PublicCase:
    task: str
    dicom: str
    patient_id: str
    initial: PublicStage
    turns: tuple[PublicStage, ...]

    @classmethod
    def from_dict(cls, value):
        if set(value) != {"task", "dicom", "patient_id", "initial", "turns"}:
            raise ValueError("Public case contains missing, unknown or private fields")
        def stage(row):
            if set(row) != {"key", "scorer_stage", "question", "image_paths"}:
                raise ValueError("Public stage contains missing, unknown or private fields")
            if not all(isinstance(row[key], str) and row[key] for key in ("key", "scorer_stage", "question")) or not isinstance(row["image_paths"], (list, tuple)) or not all(isinstance(p, str) for p in row["image_paths"]):
                raise ValueError("Malformed public stage")
            return PublicStage(row["key"], row["scorer_stage"], row["question"], tuple(row["image_paths"]))
        result = cls(value["task"], value["dicom"], value["patient_id"], stage(value["initial"]), tuple(stage(r) for r in value["turns"]))
        keys = [turn.key for turn in result.turns]
        if result.initial.key != "init" or len(set(keys)) != len(keys) or not keys or keys[-1] != "final" or "measurement" not in keys:
            raise ValueError("Incomplete or duplicate public stage graph")
        return result


@dataclass(frozen=True)
class Evidence:
    public: dict = field(default_factory=dict)
    images: tuple[str, ...] = ()
    expected: tuple[str, ...] | None = None
    source: str = "unsupported"
    available: bool = False

    def validate(self, stage):
        if self.expected is not None and (not self.available or not self.expected or not set(self.expected) <= set(parse_mcq_options(stage.question))):
            raise ValueError("Conclusive evidence must select legal options and declare its source available")
        # The VLM gets measurements/uncertainty/rules, not the controller option.
        forbidden = {"answer", "reference", "reference_answer", "correct", "score", "expected_option", "expected", "corrupted", "family"}
        def visit(value):
            if isinstance(value, dict):
                if forbidden & set(value):
                    raise ValueError("Private/outcome/controller field in public evidence")
                for item in value.values():
                    visit(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)
        visit(self.public)


def render(stage, letters):
    options = parse_mcq_options(stage.question)
    return "FINAL ANSWER: " + "; ".join(f"({letter}) {options[letter]}" for letter in sorted(letters))


def option_plurality(question, responses):
    """Count complete valid option sets, including multi-select/two-letter spaces."""
    legal = set(parse_mcq_options(question))
    ballots = [tuple(sorted(set(selected_option_letters(question, text)))) for text in responses]
    counts = Counter(ballot for ballot in ballots if ballot and set(ballot) <= legal)
    if not counts:
        return responses[0]
    winner = min(counts, key=lambda ballot: (-counts[ballot], ballot))
    return responses[ballots.index(winner)]


FEEDBACK = "Reconsider only this stage using the displayed inputs and the accepted prior context. Select your best option or options; do not revise earlier accepted answers."
EVIDENCE_PROMPT = "Use the following independently computed measurements, uncertainty and protocol rules together with the images to choose your own option. Unavailable or unknown evidence is not a negative finding.\n"


def run_trace(*, case: PublicCase, arm: str, prefix: list[dict], generate: Callable,
              provider: Callable, budget: CallBudget, baseline: dict | None = None,
              intervention_stages=("bodypart",), samples=3, dependency_audit=True) -> dict:
    if arm not in ARMS or samples < 2:
        raise ValueError("Unknown arm or invalid sample count")
    history = copy.deepcopy(prefix)
    outputs, actions, calls, timing = [], [], [], []
    start_calls = budget.spent
    begun = time.perf_counter()
    stopped = None
    evidence_arms = {"tools_only", "vlm_plus_evidence", "always_tool", "selective_tool"}
    old = {row["key"]: row for row in (baseline or {}).get("outputs", [])}
    try:
        for turn in case.turns:
            parent_hash = digest(history)
            accepted_query, accepted_images = turn.question, tuple(turn.image_paths)
            native_replay_queried = False
            evidence = Evidence()
            if arm in evidence_arms:
                started = time.perf_counter()
                evidence = provider(case, turn, copy.deepcopy(history))
                evidence.validate(turn)
                timing.append({"key": turn.key, "phase": "evidence", "seconds": time.perf_counter() - started})
            def call(query=turn.question, sample=0, sampled=False, images=turn.image_paths):
                nonlocal accepted_query, accepted_images
                budget.charge()
                accepted_query, accepted_images = query, tuple(images)
                record = generate(case, turn, query, tuple(images), copy.deepcopy(history), sample, sampled)
                calls.append(copy.deepcopy(record))
                return record["response"]
            cached = old.get(turn.key)
            reusable = cached is not None and cached["parent_sha256"] == parent_hash
            if arm == "tools_only":
                if evidence.expected is None:
                    actions.append({"key": turn.key, "action": "ABSTAIN_INCOMPLETE", "source": evidence.source})
                    stopped = "unsupported_or_inconclusive_evidence"
                    break
                response, action = render(turn, evidence.expected), "DIRECT_SELECT"
            elif arm == "always_tool" and evidence.expected is not None:
                response, action = render(turn, evidence.expected), "DIRECT_SELECT"
            elif arm == "vlm_plus_evidence":
                response = call(turn.question + "\n\n" + EVIDENCE_PROMPT + json.dumps(evidence.public, sort_keys=True), images=turn.image_paths + evidence.images)
                action = "EVIDENCE_CONDITIONED_GENERATE"
            elif arm == "suffix_restart":
                response, action = call(sampled=True), "SUFFIX_RESTART_GENERATE"
            else:
                response = cached["response"] if reusable else call()
                native_replay_queried = reusable
                action = "NATIVE_PASS_THROUGH"
                if turn.scorer_stage in intervention_stages:
                    if arm == "retry_only":
                        response, action = call(turn.question + "\n\n" + FEEDBACK), "BLIND_RETRY"
                    elif arm == "sampled_plurality":
                        response = option_plurality(turn.question, [call(sample=i, sampled=True) for i in range(samples)])
                        action = "PLURALITY"
                if arm == "selective_tool":
                    if evidence.expected is None:
                        action = "ABSTAIN_PASS_THROUGH"
                    elif set(selected_option_letters(turn.question, response)) == set(evidence.expected):
                        action = "PRESERVE"
                    else:
                        response, action = render(turn, evidence.expected), "DIRECT_SELECT"
            if action == "DIRECT_SELECT":
                # No enriched VLM query generated this deterministic response.
                accepted_query, accepted_images = turn.question, tuple(turn.image_paths)
            accepted_input = {"key": turn.key, "question": accepted_query, "images": list(accepted_images), "response": response}
            if accepted_query != turn.question or accepted_images != tuple(turn.image_paths):
                accepted_input.update(stage_question=turn.question, stage_images=list(turn.image_paths))
            output = {"key": turn.key, "response": response, "parent_sha256": parent_hash, "accepted_input": copy.deepcopy(accepted_input)}
            # Record exact query/image context, not just a choice letter.
            history.append(accepted_input)
            outputs.append(output)
            actions.append({"key": turn.key, "action": action, "source": evidence.source,
                            "evidence_sha256": digest(evidence.public), "available": evidence.available,
                            "conclusive": evidence.expected is not None, "shared_native_replay": native_replay_queried})
        if dependency_audit:
            replay = copy.deepcopy(prefix)
            for turn, output in zip(case.turns, outputs):
                if digest(replay) != output["parent_sha256"]:
                    raise ValueError("Stale downstream prefix accepted")
                replay.append(copy.deepcopy(output["accepted_input"]))
    except Exhausted:
        stopped = "additional_call_budget_exhausted"
    return {"task": case.task, "dicom": case.dicom, "arm": arm, "prefix": copy.deepcopy(prefix),
            "outputs": outputs, "actions": actions, "calls": calls,
            "incremental_calls": budget.spent - start_calls, "complete_suffix": len(outputs) == len(case.turns),
            "stop_reason": stopped, "evidence_timing": timing, "observed_wall_seconds": time.perf_counter() - begun,
            "label_access_during_execution": False}


def audit_cohort(public_rows, inspected_rows, *, confirmatory, target_tasks, require_annotations=False, annotation_rows=None):
    """Image/patient disjointness and full public/private stage coverage, not image presence alone."""
    rows = [PublicCase.from_dict(row) for row in public_rows]
    seen_images = {path for row in inspected_rows for path in row.get("image_sha256", [])}
    patients = {row["patient_id"] for row in inspected_rows}
    identities = {(r["task"], r["dicom"]) for r in inspected_rows}
    problems = []
    if confirmatory and not inspected_rows:
        problems.append("missing_inspected_data_exposure_ledger")
    if not rows or set(r.task for r in rows) != set(target_tasks):
        problems.append("missing_target_tasks_or_empty_cohort")
    if len({(r.task, r.dicom) for r in rows}) != len(rows):
        problems.append("duplicate_case")
    if any(not r.patient_id for r in rows):
        problems.append("missing_patient_ids")
    if confirmatory and any(r.patient_id in patients or (r.task, r.dicom) in identities for r in rows):
        problems.append("previously_inspected_patient_or_case")
    # Image hash overlap is checked by the intake command; no path-based disjointness claim.
    labels = {(r["task"], r["dicom"]): r for r in annotation_rows or []}
    if require_annotations:
        for case in rows:
            record = labels.get((case.task, case.dicom), {})
            needed = {case.initial.key, *(t.key for t in case.turns)}
            if set(record.get("answers", {})) != needed or not record.get("adjudicator_ids") or not record.get("adjudicated_at"):
                problems.append(f"incomplete_independent_adjudication:{case.task}/{case.dicom}")
    return {"status": "PASS" if not problems else "FAIL", "cases": len(rows), "problems": problems,
            "claim_boundary": "confirmed intake only" if confirmatory else "previously inspected development data",
            "inspected_image_hashes": sorted(seen_images)}
