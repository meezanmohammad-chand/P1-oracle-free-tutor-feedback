# Oracle-Free Detection and Selective Repair of Pedagogical Hallucinations in LLM-Generated Mathematics Tutor Feedback

Code, data and run outputs for the paper:

> M. M. Chand, M. T. Khan, and T. Khan, "Oracle-Free Detection and Selective Repair of Pedagogical Hallucinations in LLM-Generated Mathematics Tutor Feedback: A Two-Model Study with Human Evaluation," submitted to *IEEE Access*, 2026.

Authors: Meezan Mohammad Chand (ORCID 0009-0002-6701-6368), Mohd Tauheed Khan (ORCID 0009-0005-5698-3194) and Tabrej Khan (ORCID 0000-0002-9510-8537), Department of Computer Science, Faculty of Engineering and Informatics, Ala-Too International University, Bishkek, Kyrgyzstan.

## What this repository contains

| Folder / file | Content |
|---|---|
| `code/` | All pipeline versions, in order (`p1_pipeline_v0_1.py` … `v1_0.py`, `p1_gptoss_v1_0/v1_1.py`, `p1_ablation_v1_1/v1_2.py`, `p1_bridge_v1_0.py`). Earlier versions are kept so that the development history is visible. |
| `data/p1_pool.json` | Evaluation pool derived from MathDial (one correct-work case and one incorrect-work case per problem, with gold labels). |
| `data/bridge_p1_items.json` | Items derived from the Bridge dataset of real tutoring conversations. |
| `full_v1.0_*` | Llama 3.3 70B runs: three neutral runs and one pressure run. |
| `gptoss_v1.1_*` | gpt-oss runs: three neutral runs and one pressure run. |
| `bridge_v1.0_*` | Bridge runs (Llama: three runs; gpt-oss: one run). |
| `ablation_*` | Executed ablations on the Llama run-1 drafts (A1 controlled, A1 v1.1 sensitivity run, A2). |
| `development_runs/` | Smoke tests, pilots and a discarded first gpt-oss run. These are **not** used for any reported result; they are kept for transparency. |
| `analysis/` | Scripts that recompute the reported numbers from the run folders. |
| `annotation/Bridge_annotation_P1_v2_filled.xlsx` | Annotation sheet for the Bridge items (labels used for the Bridge evaluation). |
| `human_rating/` | Blinded human evaluation of 160 tutor messages: rated items, both raters' answers (anonymised), transcription logs, adjudication, the key linking each message to its source, final ratings and the analysis script. See `human_rating/README.md`. |

Each run folder contains:
- `config.json`: the run settings;
- `cost.json`: the number of API calls and the cost;
- `results.jsonl`: one line per case, with the outputs of all conditions (E1–E5) and the automatic scores.

## Conditions

- E1: unchecked draft.
- E2–E4: comparison conditions as defined in the paper (Section III).
- E5: the six-stage pipeline: claim extraction, attribution check, blind solve (three samples, majority answer), claim and step check with arithmetic recomputed in code, decision gate, one selective repair, and re-verification before the message is delivered or withheld.

Gold labels are used only offline for scoring; they are never given to the models at inference.

## Reproducing the reported numbers (no API key needed)

Requires Python 3.9 or later and only the standard library. Run from the repository root:

```bash
python3 analysis/results_tables_v2.py   # -> analysis/results_tables_v2.json (Results tables)
python3 analysis/tests_holm_v2.py       # -> analysis/tests_holm_v2.md (McNemar tests, Holm correction)
```

Human-evaluation statistics (agreement table and analyses a–e):

```bash
cd human_rating
python3 analyse_human_rating.py         # output should match expected_output.txt
```

`analysis/analyse.py` is an earlier analysis kept for transparency. Its A1/A2 rows are estimates that were later replaced by the executed ablation runs.

## Re-running the pipeline (needs an API key)

The models were called through OpenRouter. The code reads the key from an environment variable; no key is stored in this repository.

```bash
export OPENROUTER_API_KEY="your-own-key"
python3 code/p1_pipeline_v1_0.py   # see the header of each script for its options
```

Model identifiers and sampling settings for every run are recorded in its `config.json`. Re-running will not give identical outputs, because the models are sampled and served by a third party.

Only the Python standard library is needed (Python 3.9 or later). The gpt-oss, ablation and Bridge scripts import `p1_pipeline_v1_0.py`, so keep all files in `code/` together.

## Licences

- Code: MIT License (see `LICENSE`).
- Data and run outputs: see `DATA_LICENSES.md`. The Bridge-derived files (including the Bridge items in `human_rating/`) are for **non-commercial use only**.

## How to cite

See `CITATION.cff`. Archived version on Zenodo: DOI: [10.5281/zenodo.25706120](https://doi.org/10.5281/zenodo.25706120)

## AI assistance

The code, the analysis scripts and the human-rating materials were prepared with the help of an AI assistant (Claude, Anthropic), under the authors' direction. The authors checked and ran all code, verified the transcribed ratings against the paper forms, and are responsible for the content of this repository.
