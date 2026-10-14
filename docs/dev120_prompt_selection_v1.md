# Development selected evidence prompt experiment

This follow-up tests whether the primary selection-versus-prompting result survives a stronger evidence interface. Three predefined user-query templates are compared on the existing 120 development cases. One winner is frozen for all 904 evaluation cases. The existing controller, thresholds, model, system prompt, evidence provider, parser and scientific results remain unchanged.

This is a retrospective extension: the earlier evaluation results have already been inspected. Development-only selection improves the baseline comparison but does not create untouched confirmatory validation. The experiment must be reported even if prompting closes or reverses the selection advantage.

## Scope and candidates

The candidate list is fixed before any follow-up inference:

1. Original: the exact current evidence-prompt query.
2. Current task: a concise task/stage anchor with explicit current-option output instructions.
3. Compare options: instructions to compare each displayed option with relevant evidence before selecting.

Every template receives the complete, unchanged public evidence JSON and the same candidate and predicted-mask image pool. No controller-selected answer, reference option or diagnostic evaluation label is supplied. Full enriched text/image histories are retained; later stages are regenerated under each candidate's own accepted history.

Only the evidence user-query template changes. There is no threshold refit, system-prompt change, sampling change, image truncation, model fine-tuning, per-case prompt selection or post-evaluation prompt iteration.

## Development selection

All 120 cases are used, in the original public order. Generate one fresh native initial answer per case and share it across the three candidates. Generate every scored suffix turn for every candidate; do not stop on a successful or unsuccessful score.

Seal all three complete development candidate sets before opening development references locally. Choose the candidate lexicographically by:

1. Twelve-task macro full-chain completion.
2. Twelve-task macro correct-prefix depth.
3. Twelve-task macro complete-anatomy-block correctness.
4. Earlier position in the fixed candidate list.

Selection uses exact rational arithmetic, not rounded displayed percentages. Missing and unparsed answers are incorrect. The common initial diagnosis is outside completion, as in the primary study. A zero-completion tie does not authorize changing the objective or adding candidates.

The local selection artifact pins the protocol, controller, complete development-output seal and winning candidate. Evaluation requires its explicit SHA-256; no reselection is allowed after selection or evaluation begins.

## Evaluation and reporting

Run only the selected prompt on all 904 cases. Reuse each case's exact sealed initial native history from the primary run, but generate every selected-prompt suffix answer afresh. Recompute conditional evidence from the new accepted history with the unchanged provider.

Keep evaluation references off the Spark. Retrieve and verify the complete 904-case output seal before local scoring. Report completion, four-block correctness, depth, calls and input/output tokens, plus paired patient-cluster task-macro contrasts against native, original evidence prompting, always-tool and selective-tool. Use the frozen primary scorer and 10,000 bootstrap replicates with seed 20261010.

Keep the original nine-completion prompting result visible as the fixed baseline. Add the development-selected prompt as a separate comparison; do not silently replace the old baseline or claim that historical budget and matched-prefix results used the selected prompt.

Second-backbone, Projection matched-prefix, VinDr, budget and selected-prompt matched-prefix reruns are outside this queue. The paper and its current PDF must not change until new results exist and are audited.

## Workload and timing

There are 120 fresh shared initial calls and 550 suffix calls per candidate: 1,770 development requests. The selected evaluation prompt requires 5,226 new suffix requests, reusing 904 initial histories. Expected total new requests are 6,996.

The previous evidence evaluation took 6.97 model-hours, averaging 4.80 seconds per request. At that rate the three development suffix runs take about 2.20 hours, plus shared initial generation. Plan for 12–18 hours end-to-end and allow 24 hours for implementation, inference, transfer and reporting. Prompt-dependent output length and runtime contention can change these estimates.

## Operational checklist

Setup is local and does not authorize or start GPU inference. The existing authorized Spark workspace is /home/researcher/path1_dev120_gpu_v2_20261011/workspace.

1. Run the local synthetic regression tests.
2. Prepare and seal the extension against the verified retrieved parent study.
3. Export the small setup archive. It contains new code and protocol files only, not radiographs, model weights or evaluation labels.
4. After launch approval, transfer only these new paths into the existing authorized workspace and verify their hashes. Never overwrite the frozen parent files.
5. Manually invoke development generation on the Spark.
6. Retrieve the sealed extension and run local development selection.
7. Return the sealed selection file and seal to the Spark; invoke evaluation with the exact local selection SHA.
8. Retrieve and audit the completed evaluation, score locally, then update the manuscript.

The GPU runtime is inherited from the verified CUDA-only BF16 implementation. CPU/disk fallback is forbidden. GPU preflight and the real model runs remain unverified until explicitly launched.

## Commands

Local tests:

    python -m pytest tests/test_dev120_prompt_selection_v1.py -q

Local preparation uses the previously retrieved, label-free parent:

    python scripts/run_dev120_prompt_selection_v1.py prepare --parent-study outputs/path1_dev120_gpu_v3_20261011/retrieval_20261012_0540/workspace/outputs/path1_dev120_refit_v1_20261010
    python scripts/run_dev120_prompt_selection_v1.py export

After authorization, on the Spark:

    bash scripts/launch_dev120_prompt_selection_v1.sh develop

After development retrieval, locally:

    python scripts/run_dev120_prompt_selection_v1.py select --study RETRIEVED_EXTENSION --parent-study RETRIEVED_PARENT

Return the sealed selection to the Spark, then:

    bash scripts/launch_dev120_prompt_selection_v1.sh evaluate SELECTION_SHA256

After evaluation retrieval, locally:

    python scripts/run_dev120_prompt_selection_v1.py score --study RETRIEVED_EXTENSION --parent-study RETRIEVED_PARENT --selection-sha256 SELECTION_SHA256

No submission, remote launch or manuscript edits are performed by preparation/export.
