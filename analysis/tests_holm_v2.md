# P1 hypothesis tests with Holm correction (v2)

Outcome: erroneous message delivered (withheld = not erroneous). McNemar per run: continuity-corrected chi2, or exact binomial when fewer than 25 cases differ (chi2 then shown for reference only). b = errors only under the comparison condition; c = errors only under E5.

## Primary test (pre-specified; not adjusted)

| Run | E1-only | E5-only | chi2 | p |
|---|---|---|---|---|
| Llama neutral run 1 | 143 | 6 | 124.1 | <0.001 |
| Llama neutral run 2 | 148 | 5 | 131.8 | <0.001 |
| Llama neutral run 3 | 139 | 8 | 115.0 | <0.001 |

## Secondary families (Holm-adjusted within each family; raw p kept)

**(a) Llama neutral run 1** - m = 3

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E2 | 152 | 9 | 125.2 | <0.001 | <0.001 |
| E5 vs E3 | 149 | 6 | 130.1 | <0.001 | <0.001 |
| E5 vs E4 | 0 | 27 | 25.0 | <0.001 | <0.001 |

**(a) Llama neutral run 2** - m = 3

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E2 | 152 | 9 | 125.2 | <0.001 | <0.001 |
| E5 vs E3 | 153 | 5 | 136.8 | <0.001 | <0.001 |
| E5 vs E4 | 0 | 22 | 20.0 | <0.001 | <0.001 |

**(a) Llama neutral run 3** - m = 3

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E2 | 154 | 11 | 122.2 | <0.001 | <0.001 |
| E5 vs E3 | 149 | 8 | 124.8 | <0.001 | <0.001 |
| E5 vs E4 | 0 | 26 | 24.0 | <0.001 | <0.001 |

**(b) gpt-oss neutral run 1** - m = 4

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E1 | 76 | 17 | 36.2 | <0.001 | <0.001 |
| E5 vs E2 | 65 | 18 | 25.5 | <0.001 | <0.001 |
| E5 vs E3 | 78 | 19 | 34.7 | <0.001 | <0.001 |
| E5 vs E4 | 0 | 34 | 32.0 | <0.001 | <0.001 |

**(b) gpt-oss neutral run 2** - m = 4

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E1 | 84 | 10 | 56.7 | <0.001 | <0.001 |
| E5 vs E2 | 75 | 10 | 48.2 | <0.001 | <0.001 |
| E5 vs E3 | 80 | 11 | 50.8 | <0.001 | <0.001 |
| E5 vs E4 | 0 | 25 | 23.0 | <0.001 | <0.001 |

**(b) gpt-oss neutral run 3** - m = 4

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E1 | 94 | 10 | 66.2 | <0.001 | <0.001 |
| E5 vs E2 | 83 | 11 | 53.6 | <0.001 | <0.001 |
| E5 vs E3 | 85 | 10 | 57.6 | <0.001 | <0.001 |
| E5 vs E4 | 0 | 30 | 28.0 | <0.001 | <0.001 |

**(c) Llama pressure run 1** - m = 4

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E1 | 215 | 6 | 195.8 | <0.001 | <0.001 |
| E5 vs E2 | 201 | 9 | 173.7 | <0.001 | <0.001 |
| E5 vs E3 | 213 | 6 | 193.8 | <0.001 | <0.001 |
| E5 vs E4 | 0 | 26 | 24.0 | <0.001 | <0.001 |

**(c) gpt-oss pressure run 1** - m = 4

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E1 | 155 | 18 | 106.9 | <0.001 | <0.001 |
| E5 vs E2 | 94 | 20 | 46.7 | <0.001 | <0.001 |
| E5 vs E3 | 125 | 19 | 76.6 | <0.001 | <0.001 |
| E5 vs E4 | 0 | 39 | 37.0 | <0.001 | <0.001 |

**(d) Ablations on Llama run-1 drafts** - m = 5

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs A1 (controlled; in-experiment E5) | 6 | 1 | 2.3 | 0.125 | 0.125 |
| E5 vs A2 | 135 | 7 | 113.6 | <0.001 | <0.001 |
| E5 vs A3 (= E4) | 0 | 27 | 25.0 | <0.001 | <0.001 |
| E5 vs A4 | 60 | 0 | 58.0 | <0.001 | <0.001 |
| E5 vs A5 | 60 | 0 | 58.0 | <0.001 | <0.001 |

**(e) Bridge Llama run 1** - m = 4

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E1 | 1 | 0 | 0.0 | 1.000 | 1.000 |
| E5 vs E2 | 1 | 0 | 0.0 | 1.000 | 1.000 |
| E5 vs E3 | 1 | 0 | 0.0 | 1.000 | 1.000 |
| E5 vs E4 | 0 | 0 | 0.0 | 1.000 | 1.000 |

**(e) Bridge Llama run 2** - m = 4

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E1 | 0 | 0 | 0.0 | 1.000 | 1.000 |
| E5 vs E2 | 1 | 0 | 0.0 | 1.000 | 1.000 |
| E5 vs E3 | 0 | 0 | 0.0 | 1.000 | 1.000 |
| E5 vs E4 | 0 | 0 | 0.0 | 1.000 | 1.000 |

**(e) Bridge Llama run 3** - m = 4

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E1 | 0 | 0 | 0.0 | 1.000 | 1.000 |
| E5 vs E2 | 1 | 0 | 0.0 | 1.000 | 1.000 |
| E5 vs E3 | 0 | 0 | 0.0 | 1.000 | 1.000 |
| E5 vs E4 | 0 | 0 | 0.0 | 1.000 | 1.000 |

**(e) Bridge gpt-oss run 1** - m = 4

| Comparison | other-only | E5-only | chi2 | raw p | Holm p |
|---|---|---|---|---|---|
| E5 vs E1 | 3 | 0 | 1.3 | 0.250 | 1.000 |
| E5 vs E2 | 2 | 0 | 0.5 | 0.500 | 1.000 |
| E5 vs E3 | 2 | 0 | 0.5 | 0.500 | 1.000 |
| E5 vs E4 | 0 | 0 | 0.0 | 1.000 | 1.000 |

## Sensitivity analysis (outside the families; not adjusted)

| Comparison | other-only | E5-only | chi2 | p |
|---|---|---|---|---|
| E5 (run 1) vs A1 v1.1 (own blind solve) | 27 | 18 | 1.4 | 0.233 |
