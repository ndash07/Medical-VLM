# Medical VLM Research

**Local Repair and Downstream Reliability in Medical VLMs: A Controlled Study**

Accepted at **AAAI 2027** (GSR-VLM track) and the **WACV 2027 FABRIC Workshop** (archival track).

A vision-language model can give the right final answer about a chest X-ray even when it makes mistakes along the way. I evaluated **MedGemma-4B** on **904 CXReasonBench cases** to see whether correcting an intermediate answer helps the model get the remaining steps right.

## What I found

**Correcting one answer rarely fixed the rest of the chain.** In a test of 75 cardiomegaly cases, we held the model’s earlier answers fixed. Tools corrected the first anatomy answer in 58 cases. In only **2 of those 58 cases** did the model answer every remaining question correctly without further help.

**Using image evidence and rules to select answers improved completion.** Across 236 cases covering cardiomegaly, image inclusion and projection, the share of fully correct chains rose from **3.0% to 13.1%**. A chain counted as correct only if every answer was right.

| Method | Fully correct chains | Completion rate |
| --- | ---: | ---: |
| MedGemma-4B alone | 7 / 236 | 3.0% |
| Tool selection using image evidence and rules | 31 / 236 | 13.1% |

Both analyses use subsets of the same 904 evaluation cases. The 75 cardiomegaly cases are part of the 236-case comparison.

## Explore the study

- [Read the workshop paper](https://drive.google.com/file/d/14ppu8DdMcdkGKIBFD2rOicbAhhzK1eHC/view?usp=sharing) or open the [submission PDF](wacv-2027-author-kit-template/submission/request_strata_20261014/alternative.pdf) and [LaTeX source](wacv-2027-author-kit-template/alternative.tex).
- Check the [cardiomegaly results](paper_artifacts/carrythrough_summary.json), [full evaluation results](paper_artifacts/primary_summary.json) and [study protocol](paper_artifacts/protocol.json).
- Browse the [evaluation code](cxreason/evaluation/), [reasoning and verification code](cxreason/path1/), [experiment configurations](configs/) and [run scripts](scripts/).
- See the [MedGemma setup guide](docs/medgemma_setup.md) and [data notes](docs/upstream_data.md) for local experiments.

The repository includes aggregate results. Protected case records, chest X-rays and model weights require separate access.

## Project history

This is my copy of our [shared research repository](https://github.com/SookX/Medical-VLM). It preserves the original commit history and [MIT licence](LICENSE). The [original technical README](https://github.com/SookX/Medical-VLM/blob/cd7f49b3533ec69a3bdbdfb3a7a18c44e11ecfdd/README.md) documents the mock pipelines and earlier experiments.
