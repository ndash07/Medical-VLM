"""Matched structured counterfactuals with a genuine semantic dependency test.

Input traces require a separately reviewed bank of legal, plausible anatomical
alternatives and bounded measurements. Labels/family names are kept outside
the detector input. Recomputing hashes on inconsistent chains deliberately
prevents a provenance-only checker from solving the semantic family.
This does not assert that unreviewed synthetic geometry is clinically realistic.
"""
from __future__ import annotations

import copy
import math
import json

from cxreason.path1.experiment_suite import digest
from cxreason.path1.evidence_controls import Exhausted

FAMILIES = ("anatomy", "measurement", "clinical_rule", "cross_stage_semantic")


def compute(operator, components):
    values = [float(x) for x in components]
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Components must be finite")
    if operator == "ratio" and len(values) == 2 and values[1] > 0:
        return values[0] / values[1]
    if operator == "symmetry" and len(values) == 2 and min(values) >= 0 and max(values) > 0:
        return abs(values[0] - values[1]) / max(values)
    if operator == "count" and len(values) == 1 and values[0].is_integer() and values[0] >= 0:
        return values[0]
    if operator == "angle" and len(values) == 6:
        x1, y1, xv, yv, x2, y2 = values
        first, second = (x1-xv, y1-yv), (x2-xv, y2-yv)
        norm = math.hypot(*first) * math.hypot(*second)
        if norm > 0:
            return math.degrees(math.acos(max(-1., min(1., sum(a*b for a, b in zip(first, second))/norm))))
    if operator == "conjunction" and all(value in {0, 1} for value in values):
        return float(all(values))
    raise ValueError(f"Unsupported or invalid structured operator: {operator}")


def decision(value, rule):
    threshold = float(rule["threshold"])
    if not math.isfinite(threshold) or rule["operator"] not in {">", ">=", "<", "<=", "=="}:
        raise ValueError("Invalid input protocol rule")
    predicate = {">": value > threshold, ">=": value >= threshold, "<": value < threshold,
                 "<=": value <= threshold, "==": value == threshold}[rule["operator"]]
    return predicate if rule.get("positive_when_predicate", True) else not predicate


def refresh_hashes(trace):
    trace["parent_sha256"] = digest({"anatomy": trace["anatomy"], "rule": trace["rule"]})
    trace["stored_parent_sha256"] = trace["parent_sha256"]
    return trace


def validate_trace(trace):
    needed = {"operator", "candidates", "anatomy", "measurement", "rule", "decision", "value_bounds", "tolerance", "image_evidence"}
    if not needed <= set(trace):
        raise ValueError("Incomplete structured trace")
    if set(trace) - needed - {"parent_sha256", "stored_parent_sha256"}:
        raise ValueError("Unknown/private fields in detector trace")
    if not isinstance(trace["decision"], bool) or not math.isfinite(float(trace["tolerance"])):
        raise ValueError("Invalid decision or tolerance")
    if trace["anatomy"] not in trace["candidates"] or trace["tolerance"] <= 0:
        raise ValueError("Invalid anatomy or tolerance")
    low, high = trace["value_bounds"]
    if not all(math.isfinite(float(x)) for x in (low, high)) or low >= high:
        raise ValueError("Invalid plausible measurement bounds")
    for candidate in trace["candidates"].values():
        value = compute(trace["operator"], candidate["components"])
        if not low <= value <= high:
            raise ValueError("Candidate geometry outside reviewed plausibility bounds")
    compute(trace["operator"], trace["measurement"]["components"])
    observed = trace["measurement"]["value"]
    if not math.isfinite(float(observed)) or not low <= observed <= high:
        raise ValueError("Observed measurement outside reviewed plausibility bounds")
    support = trace["image_evidence"]
    if not 0 <= support["support_threshold"] <= 1 or any(value is not None and (not math.isfinite(float(value)) or not 0 <= value <= 1) for value in support["candidate_support"].values()):
        raise ValueError("Invalid independent support evidence")
    return trace


def build_pair(record, family, severity):
    if family not in FAMILIES or severity not in {"small", "moderate", "large"}:
        raise ValueError("Unknown family/severity")
    if not record.get("adjudicator_ids") or not record.get("realism_review", {}).get("approved"):
        raise ValueError("Realistic counterfactual bank needs independent adjudication and realism approval")
    clean = refresh_hashes(copy.deepcopy(validate_trace(record["trace"])))
    if any(detect(clean).values()):
        # Independent visual uncertainty may exclude a clean input from this
        # construction audit; never turn a clean false positive into a true positive.
        # Grounding disagreement does not exclude it: only arithmetic/semantic/rule
        # inconsistency invalidates the claim that this input is a clean chain.
        flags = detect(clean)
        if flags["arithmetic"] or flags["semantic_dependency"] or flags["clinical_rule"]:
            raise ValueError("Reviewed clean trace is internally inconsistent")
    corrupt = copy.deepcopy(clean)
    low, high = clean["value_bounds"]
    if family in {"anatomy", "cross_stage_semantic"}:
        alternatives = [key for key in clean["candidates"] if key != clean["anatomy"] and
                        abs(compute(clean["operator"], clean["candidates"][key]["components"]) - clean["measurement"]["value"]) > clean["tolerance"]]
        if family == "cross_stage_semantic":
            # Make grounding valid in BOTH matched inputs. Otherwise an anatomy
            # checker, not semantic dependency checking, solves this ablation.
            support = clean["image_evidence"]
            alternatives = [key for key in alternatives if support["candidate_support"].get(key) is not None and
                            support["candidate_support"][key] >= support["support_threshold"]]
        alternatives.sort(key=lambda key: (abs(compute(clean["operator"], clean["candidates"][key]["components"]) - clean["measurement"]["value"]), key))
        if not alternatives:
            raise ValueError("No reviewed legal alternative with a measurable semantic difference")
        offset = {"small": 0, "moderate": len(alternatives)//2, "large": len(alternatives)-1}[severity]
        corrupt["anatomy"] = alternatives[offset]
        if family == "anatomy":
            components = list(clean["candidates"][corrupt["anatomy"]]["components"])
            value = compute(clean["operator"], components)
            corrupt["measurement"] = {"components": components, "value": value}
            corrupt["decision"] = decision(value, corrupt["rule"])
        else:
            # The matched clean control has the SAME changed, supported parent
            # and a compatible regenerated child. The corrupt child remains old.
            clean = copy.deepcopy(corrupt)
            components = list(clean["candidates"][clean["anatomy"]]["components"])
            value = compute(clean["operator"], components)
            clean["measurement"] = {"components": components, "value": value}
            clean["decision"] = decision(value, clean["rule"])
            clean = refresh_hashes(clean)
        # Semantic family retains locally valid old operands/value/decision.
        # Hash is refreshed: only checking stale hashes must fail to detect it.
    elif family == "measurement":
        delta = {"small": .02, "moderate": .05, "large": .1}[severity] * (high-low)
        if clean["operator"] in {"count", "conjunction"}:
            delta = max(1., round(delta))
        value = clean["measurement"]["value"]
        altered = value + delta if value + delta <= high else value - delta
        if not low <= altered <= high or abs(altered-value) <= clean["tolerance"]:
            raise ValueError("No plausible measurable arithmetic perturbation")
        corrupt["measurement"]["value"] = altered
        corrupt["decision"] = decision(altered, corrupt["rule"])
    else:
        corrupt["decision"] = not clean["decision"]
    corrupt = refresh_hashes(corrupt)
    if digest(corrupt) == digest(clean):
        raise ValueError("Corruption must change the trace")
    return {"id": f"{record['task']}/{record['dicom']}/{family}/{severity}", "task": record["task"],
            "dicom": record["dicom"], "family": family, "severity": severity,
            "clean": clean, "corrupt": corrupt, "realism_review": record["realism_review"],
            "requires_further_clinical_review": True}


def detect(trace, *, semantic_audit=True):
    """Receive public state and independent evidence only, never reference/family."""
    validate_trace(trace)
    arithmetic_value = compute(trace["operator"], trace["measurement"]["components"])
    parent_value = compute(trace["operator"], trace["candidates"][trace["anatomy"]]["components"])
    tolerance = trace["tolerance"]
    scores = trace["image_evidence"]["candidate_support"]
    anatomy_support = scores.get(trace["anatomy"])
    return {"anatomy": anatomy_support is not None and anatomy_support < trace["image_evidence"]["support_threshold"],
            "arithmetic": abs(arithmetic_value-trace["measurement"]["value"]) > tolerance,
            "clinical_rule": trace["decision"] != decision(trace["measurement"]["value"], trace["rule"]),
            "semantic_dependency": semantic_audit and abs(parent_value-arithmetic_value) > tolerance,
            "stale_hash": trace.get("stored_parent_sha256") != trace.get("parent_sha256")}


def deterministic_repair(trace, *, semantic_audit=True):
    repaired = copy.deepcopy(trace)
    flags = detect(repaired, semantic_audit=semantic_audit)
    scores = repaired["image_evidence"]["candidate_support"]
    supported = [key for key, value in scores.items() if value is not None and value >= repaired["image_evidence"]["support_threshold"] and key in repaired["candidates"]]
    if flags["anatomy"]:
        if len(supported) != 1:
            return None  # abstention is not success
        repaired["anatomy"] = supported[0]
    if flags["anatomy"] or flags["arithmetic"] or flags["semantic_dependency"]:
        components = list(repaired["candidates"][repaired["anatomy"]]["components"])
        repaired["measurement"] = {"components": components, "value": compute(repaired["operator"], components)}
    repaired["decision"] = decision(repaired["measurement"]["value"], repaired["rule"])
    return refresh_hashes(repaired)


def gated_vlm_repair(trace, generate, budget, *, semantic_audit=True):
    """Retry a flagged field once, then regenerate only its dependent suffix.

The callback receives field/current state/accepted parents, never the mutation
family or clean reference. Every child-generation call is charged. Incomplete
repairs are abstentions, not successful restoration of an obsolete suffix.
"""
    working = copy.deepcopy(trace)
    flags = detect(working, semantic_audit=semantic_audit)
    if not any(flags.values()):
        return {"trace": working, "calls": [], "complete": True, "attempted": False}
    first = 0 if flags["anatomy"] else (1 if flags["arithmetic"] or flags["semantic_dependency"] or flags["stale_hash"] else 2)
    fields = ("anatomy", "measurement", "decision")
    calls, history = [], []
    try:
        for index in range(first, 3):
            field = fields[index]
            context = {"operator": working["operator"], "candidates": working["candidates"], "image_evidence": working["image_evidence"], "rule": working["rule"], "current_field": {field: working[field]}}
            if index >= 1:
                context["accepted_anatomy"] = working["anatomy"]
            if index >= 2:
                context["accepted_measurement"] = working["measurement"]
            prompt = ("Re-examine only the requested field using the radiograph, accepted upstream state and independently computed evidence. "
                      "Return a JSON object containing only that field. Do not revise earlier accepted fields.\n"
                      + json.dumps({"requested_field": field, "context": context}, sort_keys=True))
            budget.charge()
            record = generate(field, prompt, copy.deepcopy(history))
            calls.append(copy.deepcopy(record))
            text = record["response"]
            left, right = text.find("{"), text.rfind("}")
            payload = json.loads(text[left:right+1])
            if set(payload) != {field}:
                raise ValueError("VLM may update only the requested field")
            value = payload[field]
            if field == "anatomy" and value not in working["candidates"]:
                raise ValueError("Illegal anatomical candidate")
            if field == "measurement":
                if set(value) != {"components", "value"}:
                    raise ValueError("Malformed structured measurement")
                compute(working["operator"], value["components"])
                if not math.isfinite(float(value["value"])) or not working["value_bounds"][0] <= value["value"] <= working["value_bounds"][1]:
                    raise ValueError("Measurement outside reviewed bounds")
            if field == "decision" and not isinstance(value, bool):
                raise ValueError("Decision must be Boolean")
            working[field] = value
            history.append({"field": field, "question": prompt, "response": text})
    except (Exhausted, ValueError, TypeError, KeyError):
        return {"trace": None, "calls": calls, "complete": False, "attempted": True}
    return {"trace": refresh_hashes(working), "calls": calls, "complete": True, "attempted": True}
