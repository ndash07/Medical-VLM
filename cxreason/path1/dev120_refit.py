"""Fresh development-only gate fitting; no old policy or result-table loads.

Existing feature definitions are reused, not claimed to be clean-room design.
This module consumes reference answers ONLY in fit_policy. Runtime evidence
has no label argument and uses a policy sealed before evaluation inference.
"""
from __future__ import annotations

import copy
import itertools
import math
import statistics
from dataclasses import asdict, replace
from pathlib import Path

from cxreason.path1.evidence_controls import anatomy_option, measurement_option
from cxreason.path1.experiment_suite import Evidence
from cxreason.path1.practical_verifiers import (
    PracticalFinalConsistencyVerifier, _normalize, _numeric_interval,
    parse_inclusion_labels, parse_mcq_options, selected_option_letters,
)
from cxreason.path1.protocol_criteria import (
    ProtocolCriterionVerifier, ProtocolRefinedCriterionVerifier,
    CRITERION_CONCEPTS, REFINED_PROMPT_ANCHORS,
)
from cxreason.path1.runtime_visual_adapters import certified_panel, projection_interval_options


def partition(rows, per_task=10):
    """Input order is the original benchmark index, never scored output order."""
    if per_task <= 0:
        raise ValueError("Positive development count required")
    if not rows:
        raise ValueError("Empty benchmark inventory")
    identities = [(r['task'], r['dicom']) for r in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate task/case identity")
    counts, development, remaining = {}, [], []
    for row in rows:
        if not row.get('patient_id') or not row.get('image_sha256'):
            raise ValueError("Reliable patient ID and original image hashes required")
        count = counts.get(row['task'], 0)
        (development if count < per_task else remaining).append(row)
        counts[row['task']] = count + 1
    if any(n < per_task for n in counts.values()):
        raise ValueError("Task has insufficient development cases")
    patients = {r['patient_id'] for r in development}
    images = {h for r in development for h in r['image_sha256']}
    evaluation, purged = [], []
    for row in remaining:
        overlap = row['patient_id'] in patients or bool(images & set(row['image_sha256']))
        (purged if overlap else evaluation).append(row)
    assert not patients & {r['patient_id'] for r in evaluation}
    assert not images & {h for r in evaluation for h in r['image_sha256']}
    return development, evaluation, purged


def feature_record(case, prediction):
    """Raw public features, using only fixed pretrained masks and panels."""
    from cxreason.path1.independent_verifiers import (
        score_lung_candidates, score_projection_candidates,
        independent_inclusion_geometry, independent_projection_geometry,
        independent_cardiothoracic_geometry,
    )
    from cxreason.path1.cardiomegaly_verifiers import score_cardiomegaly_candidates
    from cxreason.path1.cardiomegaly_runtime import view_from_prompt
    scorers = {'inclusion': score_lung_candidates, 'projection': score_projection_candidates,
               'cardiomegaly': score_cardiomegaly_candidates}
    geometries = {'inclusion': independent_inclusion_geometry,
                  'projection': independent_projection_geometry,
                  'cardiomegaly': independent_cardiothoracic_geometry}
    if case.task not in scorers:
        raise ValueError("No raw visual adapter for this task")
    geometry = geometries[case.task](prediction)
    return {'task': case.task, 'dicom': case.dicom, 'patient_id': case.patient_id,
            'source_image_sha256': prediction.source_sha256, 'weights_sha256': prediction.weights_sha256,
            'panels': {t.key: [asdict(r) for r in scorers[case.task](t, prediction)]
                       for t in case.turns if t.scorer_stage == 'bodypart'},
            'geometry': asdict(geometry) if geometry else None,
            'view': view_from_prompt(case.initial.question), 'crop_box': list(prediction.crop_box)}


def anatomy_selection(task, question, scores, policy, found=()):
    if not policy.get('enabled') or not scores or any(s['overlay_fraction'] <= 0 for s in scores):
        return None, set(found)
    if task == 'inclusion':
        label = anatomy_option(scores, question, policy)
        return ((label,) if label else None), set(found)
    classes = []
    names = ('lung', 'scapula') if task == 'projection' else ('heart', 'thoracic_width')
    fields = ('lung_dice', 'scapula_dice') if task == 'projection' else ('heart_dice', 'thoracic_span_iou')
    for score in scores:
        a, b = (score[k] for k in fields)
        if a >= policy['positive'] and b < policy['positive']:
            value = names[0]
        elif b >= policy['positive'] and a < policy['positive']:
            value = names[1]
        elif a <= policy['negative'] and b <= policy['negative']:
            value = 'negative'
        else:
            value = None
        classes.append(value)
    selected, updated, _ = certified_panel(question, classes, names, found)
    return selected, updated


def _fit_anatomy(task, cases, features, labels, spec):
    fit = spec['fitting']
    if task == 'inclusion':
        grid = ({'min_dice': p, 'max_special_dice': n, 'min_dice_margin': m, 'enabled': True}
                for p, n, m in itertools.product(fit['positive_grid'], fit['negative_grid'], fit['margin_grid']) if n < p)
    else:
        grid = ({'positive': p, 'negative': n, 'enabled': True}
                for p, n in itertools.product(fit['positive_grid'], fit['negative_grid']) if n < p)
    best, best_key = None, None
    for policy in grid:
        correct, wrong, patients = 0, 0, set()
        for case in cases:
            found = set()
            for turn in case.turns:
                if turn.scorer_stage != 'bodypart':
                    continue
                selected, updated = anatomy_selection(task, turn.question,
                    features[(task, case.dicom)]['panels'][turn.key], policy, found)
                reference = set(selected_option_letters(turn.question, labels[(task, case.dicom)][turn.key]))
                if not reference:
                    raise ValueError("Unparsed development anatomy reference")
                if selected is not None:
                    if set(selected) == reference:
                        correct += 1
                        patients.add(case.patient_id)
                    else:
                        wrong += 1
                # A later panel is fitted only from a certified correct prefix.
                # Never invent missing prior anatomy classes from a label.
                if selected is None or set(selected) != reference:
                    break
                found = updated
        if wrong or len(patients) < fit['minimum_conclusive_patients']:
            continue
        key = (correct, policy.get('min_dice', policy.get('positive')), -policy.get('max_special_dice', policy.get('negative')),
               policy.get('min_dice_margin', 0))
        if best_key is None or key > best_key:
            best, best_key = {**policy, 'development_correct_turns': correct,
                              'development_wrong_turns': wrong, 'conclusive_patients': len(patients)}, key
    return best or {'enabled': False, 'reason': 'no_zero_error_policy_with_minimum_development_patient_coverage'}


def numeric_envelope(samples, minimum_patients):
    """Samples: patient, raw proxy, lower/upper reference option bounds.

    Unit slope is fixed; no old coefficients or selected residuals are used.
    These are development option-label envelopes, NOT confidence intervals.
    """
    if len({s[0] for s in samples}) < minimum_patients:
        return {'enabled': False, 'reason': 'insufficient_finite_development_intervals'}
    if any(not all(math.isfinite(v) for v in s[1:]) or s[2] > s[3] for s in samples):
        raise ValueError("Invalid numeric calibration sample")
    offset = statistics.median((lo + hi) / 2 - raw for _, raw, lo, hi in samples)
    return {'enabled': True, 'offset': offset,
            'residual_low': min(lo - raw - offset for _, raw, lo, hi in samples),
            'residual_high': max(hi - raw - offset for _, raw, lo, hi in samples),
            'patients': len({s[0] for s in samples}), 'samples': len(samples),
            'boundary': 'development option-label envelope; not independent clinical measurement or confidence interval'}


def fit_policy(cases, feature_rows, label_rows, spec):
    """Caller must supply the exact development partition, never test rows."""
    keys = {(c.task, c.dicom) for c in cases}
    if len(keys) != len(cases) or not cases:
        raise ValueError("Empty or duplicate development set")
    if {(r['task'], r['dicom']) for r in label_rows} != keys or len(label_rows) != len(keys):
        raise ValueError("Labels are not exactly the development partition")
    visual_keys = {k for k in keys if k[0] in spec['visual_tasks']}
    if {(r['task'], r['dicom']) for r in feature_rows} != visual_keys or len(feature_rows) != len(visual_keys):
        raise ValueError("Features are not exactly the visual development partition")
    features = {(r['task'], r['dicom']): r for r in feature_rows}
    labels = {(r['task'], r['dicom']): r['answers'] for r in label_rows}
    if any(features[(c.task, c.dicom)]['patient_id'] != c.patient_id for c in cases if c.task in spec['visual_tasks']):
        raise ValueError("Development feature patient mismatch")
    result = {'status': 'fitted_development_only_not_validation', 'tasks': {},
              'prior_design_exposure_remains': True, 'development_cases': len(cases)}
    for task in spec['visual_tasks']:
        selected = [c for c in cases if c.task == task]
        anatomy = _fit_anatomy(task, selected, features, labels, spec)
        samples, region_rows = [], {}
        for case in selected:
            feature = features[(task, case.dicom)]
            geometry = feature['geometry']
            if geometry is None:
                continue
            turn = next(t for t in case.turns if t.scorer_stage == 'measurement')
            letters = selected_option_letters(turn.question, labels[(task, case.dicom)][turn.key])
            options = parse_mcq_options(turn.question)
            if not letters or any(k not in options for k in letters):
                raise ValueError("Unparsed development measurement reference")
            if task == 'inclusion':
                regions = parse_inclusion_labels(options[letters[0]]) if len(letters) == 1 else None
                if regions is None:
                    raise ValueError("Unknown development Inclusion reference format")
                for region, margin in geometry['margins'].items():
                    region_rows.setdefault(region, []).append((case.patient_id, margin, regions[region]))
            elif task == 'cardiomegaly':
                if feature['view'] not in spec['fitting']['cardiomegaly_views']:
                    continue
                interval = _numeric_interval(options[letters[0]]) if len(letters) == 1 else None
                if interval and all(math.isfinite(v) for v in interval):
                    samples.append((case.patient_id, geometry['raw_ctr'], *interval))
            else:
                for letter in letters:
                    text = options[letter]
                    side = next((s for s in ('right', 'left') if _normalize(text).startswith(s)), None)
                    interval = _numeric_interval(text)
                    if side and interval and all(math.isfinite(v) for v in interval):
                        samples.append((case.patient_id, geometry[side + '_ratio'], *interval))
        if task == 'inclusion':
            thresholds, support = {}, {}
            for region in ('apex_right', 'apex_left', 'side_right', 'side_left', 'bottom_right', 'bottom_left'):
                rows = region_rows.get(region, [])
                positives = {p for p, _, yes in rows if yes}
                negatives = {p for p, _, yes in rows if not yes}
                threshold, count = 1.01, 0
                if len(positives) >= spec['fitting']['minimum_conclusive_patients'] and negatives:
                    for candidate in spec['fitting']['inclusion_margin_grid']:
                        if any(m >= candidate for _, m, yes in rows if not yes):
                            continue
                        coverage = sum(m >= candidate for _, m, yes in rows if yes)
                        if coverage > count or coverage == count and candidate > threshold:
                            threshold, count = candidate, coverage
                thresholds[region] = threshold
                support[region] = {'positive_patients': len(positives), 'negative_patients': len(negatives), 'certifications': count}
            measurement = {'enabled': any(v <= 1 for v in thresholds.values()), 'thresholds': thresholds, 'development_support': support}
        else:
            measurement = numeric_envelope(samples, spec['fitting']['minimum_numeric_patients'])
        result['tasks'][task] = {'anatomy': anatomy, 'measurement': measurement}
    return result


class RefitEvidence:
    """Only public cases/features and the newly fitted policy enter runtime."""
    def __init__(self, policy, features, image_paths):
        self.policy, self.features, self.image_paths = policy, features, image_paths

    def __call__(self, case, turn, history):
        value = self._evaluate(case, turn, history)
        # A fixed stage anchor, frozen BEFORE new evaluation outputs exist.
        # No selected option or diagnostic label is supplied to the model.
        return replace(value, public={**value.public, 'current_stage': turn.scorer_stage,
                       'current_question': turn.question,
                       'task_instruction': 'Answer only this current multiple-choice question using its displayed option labels. '
                                           'Do not answer an earlier diagnosis or a different stage. Unknown evidence is not a negative finding.'})

    def _evaluate(self, case, turn, history):
        if turn.scorer_stage == 'criteria':
            letter, reason = ProtocolCriterionVerifier(case.task).expected_letter(turn)
            concept = CRITERION_CONCEPTS[case.task]
            return Evidence(public={'protocol_concept': asdict(concept), 'mapping_status': reason},
                            expected=(letter,) if letter else None, available=True, source='fixed_protocol_semantics')
        if turn.scorer_stage == 'custom_criteria' and case.task in REFINED_PROMPT_ANCHORS:
            letter, reason = ProtocolRefinedCriterionVerifier(case.task).expected_letter(turn)
            return Evidence(public={'refinement_anchors': list(REFINED_PROMPT_ANCHORS[case.task]), 'mapping_status': reason},
                            expected=(letter,) if letter else None, available=True, source='fixed_protocol_refinement')
        if turn.scorer_stage == 'final':
            measurement = next(t for t in case.turns if t.scorer_stage == 'measurement')
            response = next((r['response'] for r in history if r['key'] == measurement.key), '')
            verifier = PracticalFinalConsistencyVerifier(task=case.task, initial_question=case.initial.question,
                                                        measurement_question=measurement.question)
            inference = verifier.infer(response)
            letter = None
            if len(inference.possible_positive) == 1:
                positive, negative = verifier._final_polarity(turn.question)
                letter = positive if next(iter(inference.possible_positive)) else negative
            return Evidence(public={'conditional_rule': inference.reason, 'rule_inputs': inference.evidence,
                                    'warning': 'Conditional consistency is not independent correctness'},
                            expected=(letter,) if letter else None, available=bool(inference.possible_positive), source='conditional_protocol_rule')
        if case.task not in self.policy['tasks'] or turn.scorer_stage not in {'bodypart', 'measurement'}:
            return Evidence(public={'availability': 'unsupported', 'task_stage': [case.task, turn.scorer_stage]})
        feature = self.features(case)
        policy = self.policy['tasks'][case.task]
        public = {'geometry': feature['geometry'], 'crop_box': feature['crop_box'],
                  'source_image_sha256': feature['source_image_sha256'], 'weights_sha256': feature['weights_sha256'],
                  'warning': 'Predicted features on benchmark-linked public candidates; refitted on development only'}
        expected, found, error = None, set(), None
        prior = {r['key']: r for r in history}
        for stage in case.turns:
            if stage.key == turn.key:
                break
            if stage.scorer_stage != 'bodypart':
                continue
            selection, updated = anatomy_selection(case.task, stage.question, feature['panels'][stage.key], policy['anatomy'], found)
            accepted = prior.get(stage.key)
            if (accepted is None or selection is None or set(selection) != set(selected_option_letters(stage.question, accepted['response']))
                    or accepted.get('stage_question', accepted.get('question')) != stage.question
                    or tuple(accepted.get('stage_images', accepted.get('images', ()))) != stage.image_paths):
                error = 'accepted_anatomy_not_certified'
                break
            found = updated
        if turn.scorer_stage == 'bodypart':
            public.update(candidate_overlaps=feature['panels'][turn.key], gate=policy['anatomy'])
            expected, _ = anatomy_selection(case.task, turn.question, feature['panels'][turn.key], policy['anatomy'], found)
        elif feature['geometry'] is not None:
            fitted = policy['measurement']
            public.update(gate=fitted)
            if fitted.get('enabled'):
                if case.task == 'inclusion':
                    certified = [k for k, value in feature['geometry']['margins'].items() if value >= fitted['thresholds'][k]]
                    letter = measurement_option(turn.question, certified)
                    expected = (letter,) if letter else None
                    public.update(certified_included=certified, unknown_regions=sorted(set(fitted['thresholds']) - set(certified)))
                elif case.task == 'projection' and found == {'lung', 'scapula'}:
                    intervals = {s: (feature['geometry'][s + '_ratio'] + fitted['offset'] + fitted['residual_low'],
                                     feature['geometry'][s + '_ratio'] + fitted['offset'] + fitted['residual_high']) for s in ('right', 'left')}
                    public['development_envelopes'] = intervals
                    expected = projection_interval_options(turn.question, intervals)
                elif case.task == 'cardiomegaly' and feature['view'] == 'PA' and found == {'heart', 'thoracic_width'}:
                    low = feature['geometry']['raw_ctr'] + fitted['offset'] + fitted['residual_low']
                    high = feature['geometry']['raw_ctr'] + fitted['offset'] + fitted['residual_high']
                    matches = [k for k, text in parse_mcq_options(turn.question).items()
                               if (interval := _numeric_interval(text)) is not None and 0 <= low <= high <= 1 and interval[0] <= low <= high <= interval[1]]
                    public['development_envelope'] = [low, high]
                    expected = tuple(matches) if len(matches) == 1 else None
        public['anatomy_status'] = error or 'compatible'
        return Evidence(public=copy.deepcopy(public), images=tuple(self.image_paths(case)),
                        expected=None if error else expected, available=True, source='dev120_refitted_raw_visual_evidence')
