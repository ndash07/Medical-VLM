"""A bounded prompt follow-up; does not modify the frozen controller or engine."""
from __future__ import annotations

import copy
import json
import time
from collections import Counter
from fractions import Fraction

from cxreason.path1.experiment_suite import EVIDENCE_PROMPT, digest

CANDIDATES = ('original', 'current_task', 'compare_options')
INSTRUCTIONS = {
    'current_task': (
        'Answer only the current multiple-choice task below. The earlier dialogue '
        'is accepted context, not a new question. Use the current option text and '
        'displayed candidate panels together with the supplied evidence. Do not '
        'substitute a previous diagnosis for an anatomy, criterion or measurement '
        'answer. Unknown evidence is not a negative finding. Respect whether the '
        'question requires one or several options. Return FINAL ANSWER: followed '
        'by the selected option letter(s) and their current option text.'),
    'compare_options': (
        'Answer the current multiple-choice question, not an earlier stage. '
        'Before selecting, compare each displayed option with the current task '
        'and supplied evidence. For anatomical panels, relate the relevant '
        'structures to each candidate and its overlap quantities. For numeric '
        'questions, use the quantities and uncertainty applicable to that '
        'question. For criterion or decision questions, use the stated protocol '
        'and accepted measurement as appropriate. Earlier answers are context, '
        'not proof that a current option is correct. Unavailable or uncertain '
        'evidence remains unknown. Follow the one/multiple-option requirement. '
        'State FINAL ANSWER: with the selected letter(s) and exact option text '
        'first; a brief explanation may follow.'),
}


def render_query(candidate, turn, evidence):
    """Keep the complete public JSON and image pool; never expose expected."""
    if candidate not in CANDIDATES:
        raise ValueError('Unknown predeclared prompt candidate')
    evidence.validate(turn)
    public = json.dumps(evidence.public, sort_keys=True)
    if candidate == 'original':
        return turn.question + '\n\n' + EVIDENCE_PROMPT + public
    return (INSTRUCTIONS[candidate] + '\n\nCURRENT STAGE: ' + turn.scorer_stage
            + '\nCURRENT QUESTION:\n' + turn.question
            + '\n\nSUPPLIED EVIDENCE:\n' + public)


def run_prompt_trace(*, case, prefix, candidate, generate, provider):
    """Generate every suffix answer from the exact accepted enriched history."""
    if candidate not in CANDIDATES:
        raise ValueError('Unknown predeclared prompt candidate')
    history = copy.deepcopy(prefix)
    outputs, actions, calls, timing = [], [], [], []
    begun = time.perf_counter()
    for turn in case.turns:
        parent = digest(history)
        start = time.perf_counter()
        evidence = provider(case, turn, copy.deepcopy(history))
        query = render_query(candidate, turn, evidence)
        images = turn.image_paths + evidence.images
        timing.append({'key': turn.key, 'phase': 'evidence',
                       'seconds': time.perf_counter() - start})
        call = generate(case, turn, query, images, copy.deepcopy(history), 0, False)
        accepted = {'key': turn.key, 'question': query, 'images': list(images),
                    'response': call['response'], 'stage_question': turn.question,
                    'stage_images': list(turn.image_paths)}
        outputs.append({'key': turn.key, 'response': call['response'],
                        'parent_sha256': parent, 'accepted_input': copy.deepcopy(accepted)})
        calls.append(copy.deepcopy(call))
        actions.append({'key': turn.key, 'action': 'EVIDENCE_CONDITIONED_GENERATE',
                        'source': evidence.source, 'evidence_sha256': digest(evidence.public),
                        'available': evidence.available, 'conclusive': evidence.expected is not None,
                        'shared_native_replay': False})
        history.append(accepted)
    return {'task': case.task, 'dicom': case.dicom, 'arm': 'vlm_plus_evidence',
            'candidate': candidate, 'prefix': copy.deepcopy(prefix),
            'outputs': outputs, 'actions': actions, 'calls': calls,
            'incremental_calls': len(calls), 'complete_suffix': True, 'stop_reason': None,
            'evidence_timing': timing, 'observed_wall_seconds': time.perf_counter() - begun,
            'label_access_during_execution': False}


def validate_reference_rows(cases, rows, phase):
    if phase not in {'development', 'evaluation'}:
        raise ValueError('Unknown reference scope')
    keys = [(r['task'], r['dicom']) for r in rows]
    expected = {(c.task, c.dicom) for c in cases}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise RuntimeError('Labels must be exactly the ' + phase + ' partition')
    labels = {key: r['answers'] for key, r in zip(keys, rows)}
    for case in cases:
        required = {case.initial.key, *(t.key for t in case.turns)}
        if set(labels[(case.task, case.dicom)]) != required:
            raise RuntimeError('Incomplete ' + phase + ' references')
    return labels


def validate_development_labels(cases, rows):
    return validate_reference_rows(cases, rows, 'development')


def selection_metrics(rows):
    if not rows:
        raise ValueError('Development outcomes must be nonempty')
    tasks = sorted({r['task'] for r in rows})
    metrics = []
    for field in ('complete', 'prefix_depth', 'anatomy_correct'):
        values = [Fraction(sum(int(r[field]) for r in rows if r['task'] == task),
                           sum(r['task'] == task for r in rows)) for task in tasks]
        metrics.append(sum(values, Fraction()) / len(tasks))
    return tuple(metrics)


def select_candidate(outcomes):
    if set(outcomes) != set(CANDIDATES):
        raise RuntimeError('All three predeclared candidates are required')
    members = [{(r['task'], r['dicom']) for r in outcomes[name]} for name in CANDIDATES]
    for name in CANDIDATES:
        if len(outcomes[name]) != len({(r['task'], r['dicom']) for r in outcomes[name]}):
            raise RuntimeError('Duplicate development outcome')
    if not members[0] or any(m != members[0] for m in members):
        raise RuntimeError('Candidate development cohorts differ')
    metrics = {name: selection_metrics(outcomes[name]) for name in CANDIDATES}
    winner = max(CANDIDATES, key=lambda name: (*metrics[name], -CANDIDATES.index(name)))
    return winner, {
        name: {'task_macro_completion': float(value[0]),
               'task_macro_depth': float(value[1]),
               'task_macro_anatomy_correct': float(value[2]),
               'exact_selection_key': [str(v) for v in value]}
        for name, value in metrics.items()}


def validate_allocation(development, evaluation, expected_development=120, expected_evaluation=904):
    if len(development) != expected_development or len(evaluation) != expected_evaluation:
        raise RuntimeError('Frozen cohort size changed')
    for cases in (development, evaluation):
        if any(not c.patient_id for c in cases):
            raise RuntimeError('Missing patient identity')
        if len({(c.task, c.dicom) for c in cases}) != len(cases):
            raise RuntimeError('Duplicate public case')
    if {c.patient_id for c in development} & {c.patient_id for c in evaluation}:
        raise RuntimeError('Development/evaluation patient overlap')
    if expected_development == 120 and (
            len(Counter(c.task for c in development)) != 12
            or set(Counter(c.task for c in development).values()) != {10}):
        raise RuntimeError('Not ten development cases per task')
