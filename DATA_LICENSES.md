# Data licences

The MIT License in `LICENSE` covers the code only. The data and run outputs come from two public datasets and keep their licences.

| Files | Source dataset | Licence |
|---|---|---|
| `data/p1_pool.json`; all `full_v1.0_*`, `gptoss_v1.1_*`, `ablation_*` run folders; MathDial-based runs in `development_runs/` | MathDial (Macina et al., Findings of EMNLP 2023), https://huggingface.co/datasets/eth-nlped/mathdial | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| `data/bridge_p1_items.json`; `annotation/Bridge_annotation_P1_v2_filled.xlsx`; all `bridge_v1.0_*` run folders, including the Bridge smoke run in `development_runs/` | Bridge (Wang et al., NAACL 2024), https://huggingface.co/datasets/rose-e-wang/bridge | CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/): **non-commercial use only** |

Changes made: we selected items, added gold labels for our scoring, and added model outputs and automatic scores. The original datasets are not endorsed by their authors for this use.

MathDial problems are based on GSM8K (Cobbe et al., 2021; MIT License).

Our own additions (labels, model outputs, scores) are released under the same licence as the dataset they are derived from.

Please cite the original datasets as well as our paper.
