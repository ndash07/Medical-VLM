"""Answer-blind Inclusion controls; labels are absent from the execution API.

These are development mechanism experiments, not a new clinical test cohort.
One-sided lung margins certify inclusion only, never infer exclusion from a
cropped or uncertain boundary. Reference scoring belongs in a separate pass.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable

from cxreason.path1.practical_verifiers import parse_inclusion_labels, selected_option_letters
from cxreason.path1.independent_verifiers import parse_mcq_options


@dataclass(frozen=True)
class PublicTurn:
    key: str
    question: str
    image_paths: tuple[str, ...]


def anatomy_option(scores: list[dict], question: str, policy: dict) -> str | None:
    ranked = sorted(scores, key=lambda x: (-x["dice"], x["letter"]))
    special = [letter for letter, text in parse_mcq_options(question).items()
               if "need new option" in text.lower() or "none of the above" in text.lower()]
    if not ranked or ranked[0]["dice"] <= policy["max_special_dice"]:
        return special[0] if len(special) == 1 else None
    if ranked[0]["dice"] < policy["min_dice"]:
        return None
    if len(ranked) > 1 and ranked[0]["dice"] - ranked[1]["dice"] < policy["min_dice_margin"]:
        return None
    return ranked[0]["letter"]


def measurement_option(question: str, certified: list[str]) -> str | None:
    """Select only if *one* option is compatible with the positive certificates."""
    if not certified:
        return None
    compatible = []
    for letter, text in parse_mcq_options(question).items():
        labels = parse_inclusion_labels(text)
        if labels is not None and all(labels[key] for key in certified):
            compatible.append(letter)
    return compatible[0] if len(compatible) == 1 else None


def final_option(question: str, measurement_question: str, measurement: str) -> str | None:
    selected = selected_option_letters(measurement_question, measurement)
    options = parse_mcq_options(measurement_question)
    if len(selected) != 1 or selected[0] not in options:
        return None
    labels = parse_inclusion_labels(options[selected[0]])
    if labels is None:
        return None
    polarity = "yes" if all(labels.values()) else "no"
    matches = [letter for letter, text in parse_mcq_options(question).items()
               if text.strip().lower().startswith(polarity)]
    return matches[0] if len(matches) == 1 else None


def selection(question: str, letter: str) -> str:
    return f"FINAL ANSWER: ({letter}) {parse_mcq_options(question)[letter]}"


def plurality(question: str, responses: list[str]) -> str:
    ballots = [selected_option_letters(question, response) for response in responses]
    counts = Counter(ballot for ballot in ballots if len(ballot) == 1)
    if not counts:
        return responses[0]
    winner = min(counts, key=lambda ballot: (-counts[ballot], ballot))
    return responses[ballots.index(winner)]


class Exhausted(Exception):
    pass


@dataclass
class CallBudget:
    ceiling: int | None
    spent: int = 0

    def charge(self) -> None:
        if self.ceiling is not None and self.spent >= self.ceiling:
            raise Exhausted
        self.spent += 1


ARMS = ("native", "tools_only", "vlm_plus_evidence", "always_tool", "selective_tool",
        "retry_only", "sampled_plurality", "full_restart")


def run_case(*, arm: str, turns: tuple[PublicTurn, ...], prefix: list[dict],
             evidence: dict, policy: dict, generate: Callable,
             budget: CallBudget, baseline: dict[str, str] | None = None) -> dict:
    """Run a complete suffix without consulting success/failure reference labels.

    Native candidates are shared at zero *incremental* cost only when their
    complete history matches the shared baseline. Every fresh sample/retry and
    every divergent suffix call, including cached generations, is charged.
    """
    if arm not in ARMS:
        raise ValueError(arm)
    history = list(prefix)
    responses: dict[str, str] = {}
    actions = []
    calls = []
    divergent = False
    exhausted = False
    before = budget.spent
    measurement_question = next(turn.question for turn in turns if turn.key == "measurement")
    try:
        for turn in turns:
            if turn.key.startswith("bodypart"):
                expected = anatomy_option(evidence["candidate_scores"], turn.question, policy)
            elif turn.key == "measurement":
                expected = measurement_option(turn.question, evidence["certified_included"])
            else:
                expected = final_option(turn.question, measurement_question, responses.get("measurement", ""))

            def call(query: str, sample: int = 0, sampled: bool = False):
                budget.charge()
                record = generate(turn, query, history, sample, sampled)
                calls.append(record)
                return record["response"]

            if arm == "tools_only":
                if expected is None:
                    actions.append({"key": turn.key, "action": "ABSTAIN"})
                    break
                response = selection(turn.question, expected)
                action = "DIRECT_SELECT"
            elif arm == "always_tool" and expected is not None:
                response = selection(turn.question, expected)
                action = "DIRECT_SELECT"
            elif arm == "vlm_plus_evidence":
                response = call(turn.question + "\n\n" + evidence["prompt"])
                action = "EVIDENCE_CONDITIONED_GENERATE"
            elif arm == "full_restart":
                response = call(turn.question, sampled=True)
                action = "RESTART_GENERATE"
            else:
                if baseline is not None and not divergent:
                    response = baseline[turn.key]
                else:
                    response = call(turn.question)
                action = "NATIVE_PASS_THROUGH"
                if arm == "retry_only" and turn.key.startswith("bodypart"):
                    response = call(turn.question + "\n\nVerification feedback: The anatomical selection in the previous response could not be verified. Re-examine only the displayed candidates and select the best option or options.")
                    action = "BLIND_RETRY"
                elif arm == "sampled_plurality" and turn.key.startswith("bodypart"):
                    response = plurality(turn.question, [call(turn.question, i, True) for i in range(3)])
                    action = "PLURALITY"
                elif arm == "selective_tool":
                    if expected is None:
                        action = "ABSTAIN_PASS_THROUGH"
                    elif selected_option_letters(turn.question, response) == (expected,):
                        action = "PRESERVE"
                    else:
                        response = selection(turn.question, expected)
                        action = "DIRECT_SELECT"
            responses[turn.key] = response
            actions.append({"key": turn.key, "action": action, "evidence_option": expected})
            # Exact *text* history equality, not option equivalence, governs reuse.
            if baseline is not None and response != baseline[turn.key]:
                divergent = True
            history.append({"key": turn.key, "question": turn.question,
                            "images": list(turn.image_paths), "response": response})
    except Exhausted:
        exhausted = True
    return {"arm": arm, "responses": responses, "actions": actions, "calls": calls,
            "incremental_calls": budget.spent - before, "budget_exhausted": exhausted,
            "complete_suffix": len(responses) == len(turns)}
