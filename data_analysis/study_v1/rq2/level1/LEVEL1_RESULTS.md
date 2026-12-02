# RQ2 Level 1: decision consistency (study_v1)

Data: 25 resample papers x 6 models x 6 criteria x 6 draws (s00-s05) = **900 items**, 12 errored or unparsed answers dropped (mostly Opus; see items.csv `n`). n = 6 for 894 items, 5 for 3, and 4/3/2 for one Opus paper (30559186, criteria 2/4/5). **Three items have n < 4**, so the "all n >= 4" expectation does not hold; they are kept (a unanimous verdict from 2-3 draws is weak evidence). Offline, no API calls. Code: `level1_verdict_consistency.py`; tables in `tables/`.
Measures: entropy in nats (0 = identical verdicts; max ln 2 = 0.69 for 3 vs 3), share unanimous, and "s00 outlier" (s00 verdict differs from the mode of s01-s05; 898 eligible items). Brackets are 95% percentile CIs from a cluster bootstrap over the 25 papers (2000 reps, seed 20260101).

## Headline (all values pooled over criteria; C3 primary 3-class version)

| Model | Mean entropy | Unanimous | s00 outlier |
|---|---|---|---|
| Opus 5.5 | 0.000 [0, 0] | 1.000 [1.00, 1.00] | 0.000 [0, 0] |
| Gemini 4 Carbon | 0.000 [0, 0] | 1.000 [1.00, 1.00] | 0.000 [0, 0] |
| GPT 6.2 Sol | 0.012 [0, .027] | 0.980 [.96, 1.00] | 0.007 [0, .02] |
| Kimi K3.1 Pro | 0.011 [0, .030] | 0.980 [.95, 1.00] | 0.013 [0, .04] |
| DeepSeek V4.1 Flash | 0.014 [0, .032] | 0.973 [.94, 1.00] | 0.000 [0, 0] |
| Qwen 3.8 Max | 0.029 [.008, .057] | 0.947 [.89, .99] | 0.027 [0, .06] |
| **All** | 0.011 [.003, .021] | 0.980 [.96, 1.00] | 0.008 [.001, .018] |

By criterion (150 items each; unanimous share): C1 .980, C2 .980, C3 .987, C4 .973, C5 .967, C6 .993; mean entropy 0.003-0.020, all CIs include 0 at the criterion level. See `tables/per_criterion.csv`, `model_by_criterion.csv`.

## Notable differences
- Verdicts are very stable: only 18 of 900 items have any flip (max 3 of 6 draws); 2 items are 3-3 ties. Opus and Gemini are perfectly consistent on all 25 papers x 6 criteria.
- Qwen is the least consistent (only model whose CI excludes 0 on entropy; 8% non-unanimous on C5, 8% on C3). GPT concentrates its instability in C4/C5 (4 and 8% non-unanimous), DeepSeek in C1-C4, Kimi in C1/C2/C5. Between-model differences are small and CIs overlap for everything except Qwen vs the two perfect models; with 25 papers and ~1-2 unstable papers per cell, per-cell estimates are fragile.
- s00 is not special: the original draw disagrees with the other five in <1% of items, consistent with s00 being just another draw.

## Criterion 3 two-version comparison
C3 allows true/false/not_applicable. All 6 models answer "not_applicable" for 10 of the 25 papers (non-human studies), so C3 consistency is largely about that gate. Collapsing false and not_applicable into "not satisfied" changes only Qwen: it flips between false and not_applicable on 2 papers (36103250: 4 false/2 N/A; 38514804: 1 false/5 N/A). Qwen C3 unanimous goes 0.92 to 1.00; overall C3 unanimous .987 to 1.000; overall entropy .011 to .010. So Qwen's C3 instability is entirely a false-vs-N/A labelling issue, not a real change in whether n >= 50 is met. Columns `*_bin` hold the collapsed version.

## Caveats
- Only 6 draws per item and 25 papers: entropy values and "unanimous" are coarse, and a unanimous item may still flip with more draws. CIs are narrow/degenerate near 0 (bootstrap cannot show uncertainty when no paper in a cell is unstable), so treat "0 [0, 0]" as "no instability observed in 150 items", not proof of zero. By the rule of three, 0 unstable items in 150 is compatible with a true rate up to about 2%.
- Consistency is not correctness: a model can be consistently wrong, and low entropy says nothing about agreement with ground truth or with other models. Opus's perfect score includes refusals dropped from the item (n < 6), which could hide instability on hard papers.
- Instability probably concentrates on borderline papers; the 25 resample papers were chosen for the study and may not be representative of the full pool.

## Draft paragraph for the paper
We assessed decision consistency by re-querying each model six times on 25 papers for each of six criteria (900 model-paper-criterion items). Verdicts were highly stable: 98.0% of items (95% cluster-bootstrap CI over papers 96.1-99.6%) received the same verdict in every valid draw, with mean entropy 0.011 nats, and the original draw disagreed with the majority of the remaining draws in 0.8% of items. Opus 5.5 and Gemini 4 Carbon were perfectly consistent, whereas Qwen 3.8 Max was least so (94.7% unanimous), largely through false versus not-applicable labelling on the sample-size criterion. These estimates reflect sampling variability only, rest on six draws and 25 papers, and do not speak to correctness.
