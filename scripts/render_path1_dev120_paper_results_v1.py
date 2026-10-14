"""Render manuscript rows from the locally scored, sealed dev120 GPU study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORING = ROOT / 'outputs/path1_dev120_refit_v1_20261010/scoring'
LABELS = {'native': 'Native', 'tools_only': 'Tools only', 'vlm_plus_evidence': 'VLM + evidence',
          'always_tool': 'Always tool', 'selective_tool': 'Selective tool',
          'retry_only': 'Blind retry', 'sampled_plurality': 'Three-sample plurality',
          'suffix_restart': 'Suffix restart'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load():
    provenance = json.loads((SCORING / 'provenance.json').read_text())
    for name in ('summary', 'outcomes'):
        if sha(SCORING / (name + '.json')) != provenance[name + '_sha256']:
            raise RuntimeError('Scored result hash mismatch: ' + name)
    summary = json.loads((SCORING / 'summary.json').read_text())
    if summary['policy_sha256'] != provenance['policy_sha256'] or summary['untouched_validation']:
        raise RuntimeError('Result provenance/claim boundary changed')
    return summary


def macro(name, rows):
    return '\\newcommand{\\' + name + '}{%\n' + '\n'.join(row + r' \\' for row in rows) + '\n}\n'


def render(summary):
    lines = ['% BEGIN EMBEDDED DEV120 REFIT RESULTS',
             '% Generated from outputs/path1_dev120_refit_v1_20261010/scoring/summary.json.',
             '% Verified source SHA-256: 737817e5e0d4a84e9385702b113b2a2264bd27749d4e5df36e47f4caa4349067.']
    rows = []
    for arm, result in summary['arms'].items():
        tasks = result['by_task']
        selected = [tasks[t]['completed'] for t in ('inclusion', 'projection', 'cardiomegaly')]
        rows.append(' & '.join([LABELS[arm], *(str(v) for v in selected),
                    str(result['completed'] - sum(selected)), str(result['completed']),
                    f"{result['task_macro_completion_percent']:.2f}"]))
    lines.append(macro('RefitCompletionRows', rows))
    rows = []
    for arm, result in summary['selective_contrasts'].items():
        low, high = result['patient_cluster_interval95_pp']
        rows.append(f"{LABELS[arm]} & {result['task_macro_difference_pp']:.2f} & [{low:.2f}, {high:.2f}] & {result['gains']}/{result['losses']}")
    lines.append(macro('RefitContrastRows', rows))
    rows = []
    for arm in ('retry_only', 'sampled_plurality', 'suffix_restart', 'vlm_plus_evidence', 'always_tool', 'selective_tool'):
        counts = [summary['budget_runs'][arm + '_' + str(b)]['completed'] for b in (33, 45, 60, 90)]
        rows.append(' & '.join([LABELS[arm], *(str(v) for v in counts)]))
    lines.append(macro('RefitBudgetRows', rows))
    rows = []
    for task, label in (('inclusion', 'Inclusion'), ('projection', 'Projection'), ('cardiomegaly', 'Cardiomegaly')):
        size = summary['arms']['native']['by_task'][task]['cases']
        rows.append(r'\multicolumn{6}{l}{' + label + f' ($n={size}$)' + '}')
        for arm, result in summary['arms'].items():
            values = result['by_task'][task]
            rows.append(' & '.join([LABELS[arm], *(str(v) for v in values['block_correct']), f"{values['mean_depth']:.2f}"]))
    lines.append(macro('RefitStageRows', rows))
    rows = []
    for arm, result in summary['matched_prefix'].items():
        rows.append(' & '.join([LABELS[arm], str(result['target_correct']),
                    str(result['target_through_final_correct']), str(result['full_chain_complete'])]))
    lines.append(macro('RefitMatchedRows', rows))
    rows = []
    for arm, result in summary['arms'].items():
        tokens = (result['logical_input_tokens'] + result['logical_output_tokens']) / 1e6
        stopped = sum(v['incomplete_graphs'] for v in result['by_task'].values())
        rows.append(f"{LABELS[arm]} & {result['standalone_logical_calls']:,} & {tokens:.3f} & {stopped}")
    lines.append(macro('RefitCostRows', rows))
    lines.append('% END EMBEDDED DEV120 REFIT RESULTS')
    return '\n'.join(lines)


if __name__ == '__main__':
    print(render(load()))
