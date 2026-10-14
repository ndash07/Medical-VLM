"""Render the post-hoc first-failure table without changing primary result rows."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'outputs/path1_dev120_carrythrough_v1_20261012'


def load():
    seal = json.loads((FOLDER / 'seal.json').read_text())
    for name, expected in seal['files'].items():
        if hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Post-hoc analysis checksum mismatch')
    report = json.loads((FOLDER / 'summary.json').read_text())
    if hashlib.sha256((ROOT / 'scripts/analyze_path1_dev120_carrythrough_v1.py').read_bytes()).hexdigest() != report['analysis_source_sha256']:
        raise RuntimeError('Sealed analysis producer changed')
    if report['primary_arm'] != 'selective_tool' or report['tool_arms_pooled_as_independent_replications']:
        raise RuntimeError('Conditional-analysis scope changed')
    return report, seal['files']['summary.json']


def render():
    report, fingerprint = load()
    labels = [('later_anatomy', 'Later anatomy'), ('measurement', 'Measurement'),
              ('decision', 'Decision'), ('missing_reply', 'Missing reply'),
              ('unparsed_or_illegal_reply', 'Unparsed/illegal reply'),
              ('successful_continuation', 'Correct continuation')]
    counts = report['primary']['first_failure_counts']
    lines = ['% BEGIN EMBEDDED POSTHOC CARRYTHROUGH RESULTS',
             '% Source: outputs/path1_dev120_carrythrough_v1_20261012/summary.json',
             '% Verified source SHA-256: ' + fingerprint + '.',
             r'\newcommand{\CarryFailureRows}{%']
    lines.extend(f'{label} & {counts[key]} ' + r'\\' for key, label in labels)
    lines.extend(['}', '% END EMBEDDED POSTHOC CARRYTHROUGH RESULTS'])
    return '\n'.join(lines)


if __name__ == '__main__':
    print(render())
