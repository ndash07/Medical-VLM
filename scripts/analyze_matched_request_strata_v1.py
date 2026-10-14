"""Post-hoc request-type stratification of sealed matched-prefix outputs.

No model calls, policy changes, or original-result writes. Verify records,
re-score all three target-selection arms and inspect actual continuation
requests and candidate-image bytes. Write only a new analysis directory.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / 'outputs/path1_dev120_gpu_v3_20261011/retrieval_20261012_0540/workspace'
REL = 'outputs/path1_dev120_refit_v1_20261010'
RAW = SNAP / REL
LOCAL = ROOT / REL
sys.path.insert(0, str(SNAP))
from cxreason.evaluation.choice_scorer import score_choice
from cxreason.path1.experiment_suite import PublicCase
from cxreason.path1.practical_verifiers import parse_mcq_options
from scripts.score_path1_dev120_refit_v1 import audit_record

GROUPS = ('request_only', 'request_plus_candidates', 'no_request')
FAILURES = ('later_anatomy', 'measurement', 'decision', 'unparsed_or_illegal_reply', 'missing_reply', 'successful_continuation')
ARMS = ('selective_tool', 'always_tool', 'tools_only')

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def category(requests, selected):
    if not set(requests).intersection(selected):
        return 'no_request'
    return 'request_only' if set(selected) <= set(requests) else 'request_plus_candidates'

def first_failure(turns, scores, outputs):
    for turn, score in zip(turns[1:], scores[1:]):
        if score.score == 1:
            continue
        text = outputs.get(turn.key, '')
        if not text.strip():
            return 'missing_reply'
        if not score.selected or not set(score.selected) <= set(parse_mcq_options(turn.question)):
            return 'unparsed_or_illegal_reply'
        return {'bodypart': 'later_anatomy', 'measurement': 'measurement', 'final': 'decision'}[turn.scorer_stage]
    return 'successful_continuation'

def analyze(destination):
    assert not destination.exists(), 'Refusing to overwrite an existing analysis'
    provenance = read(LOCAL / 'scoring/provenance.json')
    assert sha(RAW/'policy.json') == provenance['policy_sha256']
    assert sha(RAW/'protocol.json') == provenance['protocol_sha256']
    assert sha(LOCAL/'scoring/summary.json') == provenance['summary_sha256']
    transfer = read(RAW/'transfer.json')
    assert sha(LOCAL/'evaluation_labels.json') == transfer['evaluation_labels_sha256']
    for name in ('cxreason/evaluation/choice_scorer.py', 'cxreason/path1/experiment_suite.py', 'cxreason/path1/practical_verifiers.py', 'scripts/score_path1_dev120_refit_v1.py'):
        assert sha(SNAP/name) == transfer['files'][name]
    assert sha(RAW/'evaluation_public.json') == sha(LOCAL/'evaluation_public.json')
    cases = [PublicCase.from_dict(c) for c in read(RAW/'evaluation_public.json') if c['task']=='cardiomegaly']
    labels = {(r['task'],r['dicom']):r['answers'] for r in read(LOCAL/'evaluation_labels.json')}
    seals = {'native':read(RAW/'evaluation/native/seal.json')['files']}
    seals.update({a:read(RAW/'matched_prefix'/a/'seal.json')['files'] for a in ARMS})
    evidence_hashes = {}
    def record(folder, name, arm):
        p = folder/name
        actual = sha(p)
        assert actual == seals[arm][name], 'Saved record hash drift'
        evidence_hashes[p.relative_to(ROOT).as_posix()] = actual
        return read(p)
    images = {}
    arm_rows = {}
    for arm in ARMS:
        rows = []
        for c in cases:
            name = 'cases/cardiomegaly/'+c.dicom+'.json'
            n = record(RAW/'evaluation/native',name,'native')
            r = record(RAW/'matched_prefix'/arm,name,arm)
            i = next(i for i,t in enumerate(c.turns) if t.scorer_stage=='bodypart')
            suffix = c.turns[i:]
            prefix = n['prefix']+[o['accepted_input'] for o in n['outputs'][:i]]
            audit_record(c,r,prefix=prefix,turns=suffix,policy_sha=provenance['policy_sha256'])
            assert all(a['action']=='NATIVE_PASS_THROUGH' for a in r['actions'][1:])
            answers = labels[(c.task,c.dicom)]
            outputs = {o['key']:o['response'] for o in r['outputs']}
            scored = [score_choice(stage=t.scorer_stage,question=t.question,answer=answers[t.key],response=outputs.get(t.key,'')) for t in suffix]
            native_target = score_choice(stage=suffix[0].scorer_stage,question=suffix[0].question,answer=answers[suffix[0].key],response=n['outputs'][i]['response'])
            assert native_target.score != 1
            if scored[0].score != 1:
                continue
            options = parse_mcq_options(suffix[0].question)
            request_letters = {k for k,v in options.items() if 'need new options' in v.lower()}
            group = category(request_letters,scored[0].selected)
            success = r['complete_suffix'] and all(s.score==1 for s in scored)
            failure = first_failure(suffix,scored,outputs)
            assert (failure=='successful_continuation') == success
            row = {'dicom':c.dicom,'patient_id':c.patient_id,'group':group,'target_selection':scored[0].selected,
                   'continuation_correct':success,'first_failure':failure,'next_stage':suffix[1].scorer_stage,
                   'next_turn_correct':scored[1].score==1}
            if group!='no_request':
                nxt = suffix[1]
                assert nxt.scorer_stage=='bodypart' and 'additional options are now provided' in nxt.question.lower()
                calls = [call for call in r['calls'] if call['request']['key']==nxt.key]
                assert len(calls)==1, 'Expected an actual saved generation request for additional anatomy'
                req = calls[0]['request']
                assert req['query']==nxt.question and req['images']==list(nxt.image_paths)
                assert req['history']==prefix+[r['outputs'][0]['accepted_input']]
                assert len(req['images'])==4
                for image in (*suffix[0].image_paths,*nxt.image_paths):
                    if image not in images:
                        images[image]=sha(ROOT/image)
                    assert images[image]==req['image_hashes'][image]==transfer['files'][image]
                old_hashes = {images[p] for p in suffix[0].image_paths}
                new_hashes = {images[p] for p in nxt.image_paths}
                next_options = parse_mcq_options(nxt.question)
                reference_paths = []
                for letter in scored[1].reference:
                    ordinal = re.match(r'(\d+)(?:st|nd|rd|th) image',next_options[letter],re.I)
                    assert ordinal, 'Expected a displayed candidate as next reference'
                    reference_paths.append(nxt.image_paths[int(ordinal[1])-1])
                assert reference_paths and all(images[p] not in old_hashes for p in reference_paths)
                native_next = next(o for o in n['outputs'] if o['key']==nxt.key)['accepted_input']
                assert native_next['question']==req['query'] and native_next['images']==req['images']
                row['additional_candidates'] = {'query':req['query'],'images':req['images'],
                    'new_distinct_image_hashes':len(new_hashes-old_hashes),
                    'benchmark_reference_images':reference_paths,
                    'reference_image_types':[Path(p).parent.name for p in reference_paths],
                    'all_reference_candidates_new':True,'actual_request_verified':True,
                    'same_predefined_next_turn_as_native':True}
            else:
                assert suffix[1].scorer_stage=='measurement'
            rows.append(row)
        arm_rows[arm]=rows
    summaries={}
    for arm,rows in arm_rows.items():
        summary={}
        for group in GROUPS:
            subset=[r for r in rows if r['group']==group]
            counts=Counter(r['first_failure'] for r in subset)
            summary[group]={'cases':len(subset),'patients':len({r['patient_id'] for r in subset}),
                'fully_correct_continuations':sum(r['continuation_correct'] for r in subset),
                'first_failures':{f:counts[f] for f in FAILURES},
                'next_turn_correct':sum(r['next_turn_correct'] for r in subset)}
            assert sum(counts.values())==len(subset)
        assert [summary[g]['cases'] for g in GROUPS]==[16,27,15]
        assert sum(r['continuation_correct'] for r in rows)==2
        summaries[arm]=summary
    assert all(arm_rows[a]==arm_rows[ARMS[0]] for a in ARMS[1:]), 'Tool-arm stratifications differ'
    primary=arm_rows[ARMS[0]]
    requested=[r for r in primary if r['group']!='no_request']
    global_counts=Counter(r['first_failure'] for r in primary)
    assert global_counts==Counter(later_anatomy=39,measurement=13,decision=3,unparsed_or_illegal_reply=1,successful_continuation=2)
    summary={'analysis_is_posthoc':True,'new_model_requests':0,'primary_arm':ARMS[0],
        'source_policy_sha256':provenance['policy_sha256'],'source_summary_sha256':provenance['summary_sha256'],
        'analysis_source_sha256':sha(Path(__file__)),'arms':summaries,
        'all_three_tool_arms_identical_case_level_partition':True,
        'candidate_delivery':{'request_cases':len(requested),'actual_next_requests_verified':len(requested),
            'candidate_images_per_next_turn':4,'reference_candidates_are_new_in_all_request_cases':True,
            'new_distinct_image_hash_counts':dict(Counter(r['additional_candidates']['new_distinct_image_hashes'] for r in requested)),
            'reference_image_types':dict(Counter(t for r in requested for t in r['additional_candidates']['reference_image_types'])),
            'unique_candidate_images_rehashed':len(images),
            'routing':'Predefined benchmark sequence, not an adaptive retrieval service; native receives the same next candidate turn regardless of its preceding selection.',
            'scope':'Saved request and byte-level delivery checks, not independent clinical adjudication or proof of model attention.'},
        'interpretation':'Conditional post-hoc response-type strata; not randomized comparisons or independent replications.'}
    destination.mkdir(parents=True)
    for filename,value in [('summary.json',summary),('case_outcomes.json',arm_rows),('input_hashes.json',{'records':evidence_hashes,'candidate_images':images})]:
        with (destination/filename).open('x',encoding='utf-8') as f:
            json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs/matched_request_strata_v1_20261014')
    analyze(parser.parse_args().out)
