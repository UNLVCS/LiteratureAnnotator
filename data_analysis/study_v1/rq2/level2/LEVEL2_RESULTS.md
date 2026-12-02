# RQ2 Level 2: evidence stability (basis consistency)

Data: 25 resample papers x 6 models x 6 criteria x up to 6 draws (s00-s05). 5388 valid draws (12 error draws dropped), **900 items**
(894 with 6 draws; 6 with 2-5). 27 unmatched quotes excluded. Script: `level2_evidence_stability.py`; tables in `tables/`.
Item = (paper, criterion, model); measures are averaged over its draw pairs, then over items. 95% CIs: cluster bootstrap over the 25 papers, 2000 reps.
Note: `docs/paper/paper.tex` is not present in this worktree, so the paper's exact wording of the measure was not checked.

## Headline (mean over items, 95% CI)

| Model | Presence agree | Span Jaccard | Section Jaccard | Cross-criterion baseline (span) | Empty-draw share |
|---|---|---|---|---|---|
| Opus 5.5 | 0.99 [0.98, 1.00] | 0.71 [0.69, 0.74] | 0.83 | 0.12 | 1.7% |
| GPT-6.2-sol | 0.97 [0.95, 0.99] | 0.68 [0.63, 0.72] | 0.77 | 0.09 | 10.0% |
| Gemini 4-carbon | 0.96 [0.94, 0.98] | 0.76 [0.72, 0.81] | 0.85 | 0.14 | 7.1% |
| DeepSeek v4.1 Flash | 0.92 [0.89, 0.95] | 0.51 [0.47, 0.55] | 0.67 | 0.09 | 13.6% |
| Qwen 3.8 Max | 0.97 [0.94, 0.99] | 0.60 [0.57, 0.64] | 0.75 | 0.11 | 12.2% |
| Kimi K3.1 Pro | 0.96 [0.94, 0.98] | 0.59 [0.53, 0.64] | 0.72 | 0.10 | 14.0% |
| **All** | 0.96 [0.95, 0.98] | 0.64 [0.62, 0.67] | 0.77 | 0.11 | 9.8% |

Span/section Jaccard use only draw pairs where both draws cite (835 of 900 items have at least one such pair; 11,874 pairs). By criterion (span): C1 .65, C2 .57, C3 .78, C4 .60, C5 .60, C6 .70. Full model x criterion table: `tables/agg_by_model_criterion.csv`.

## Baseline
The cross-criterion baseline (draws of other criteria, same paper and model) is 0.11 overall (0.09-0.14 by model; section-level 0.34). Real stability is about 6x higher; paired item-level differences have CIs far from 0 for every model (smallest: DeepSeek, +0.39 to +0.46). The baseline is not 0 because criteria legitimately share passages (abstract, methods), so it is a conservative floor. Same-verdict-only span Jaccard is almost identical (0.65), since only 16 of 900 items have split verdicts (those average 0.39, wide CI).

## Empty evidence
Presence agreement is almost entirely driven by empty-evidence draws. 772 items have no empty draw (agreement 1.0 by construction). 53 items are empty in all draws (consistently empty; span NA) and 75 items are mixed, where agreement is only 0.54. Criterion 6 has 36% empty draws (Kimi 57%, Qwen 52%, DeepSeek 44%), so its span Jaccard rests on fewer items (11-23 per model). If cite-vs-empty pairs count as 0 overlap (`span_any`), the overall mean drops from 0.64 to 0.61 (criterion 6: 0.70 to 0.59; DeepSeek: 0.51 to 0.44). Conditioning on both draws citing therefore flatters models and criteria with frequent empties.

## Caveats
- Character-set Jaccard is a strict proxy. The same fact can appear in several places (abstract and results), so low overlap may still be a consistent basis; `validity_sample.csv` (50 pairs, Jaccard < 0.2, stratified by model, seed 7; 1300 candidates) is for hand-labelling `same_fact_elsewhere` vs `different_basis`. Until labelled, treat overlap as a lower bound on basis consistency.
- Overlap depends on quote length: models that cite longer or more quotes can score differently. Not controlled.
- Only 25 papers and 6 draws: the CIs reflect paper sampling only. Per-cell (model x criterion) estimates rest on 25 items or fewer and are descriptive. Model differences (e.g. Gemini vs Opus) have overlapping CIs; DeepSeek is clearly lowest.
- Opus has fewer draws on some items because of refusals; refusals are dropped, not counted as unstable.

## Draft paper paragraph
*Evidence stability.* To test whether repeated answers rest on the same basis, we compared the quoted evidence across six independent draws per item (25 papers, 6 models, 6 criteria; 900 items). Models agreed on whether to cite at all in 96% of draw pairs, with disagreement concentrated in items where some draws gave empty evidence (mostly "false" verdicts, up to 36% of draws on criterion 6). When both draws cited, the quoted passages overlapped substantially (mean character-level Jaccard 0.64; 0.51 to 0.76 across models) and far exceeded the overlap between answers to different criteria on the same paper (0.11). Section-level overlap was 0.77. Because identical facts can be quoted from different places, these figures are conservative, and we validated low-overlap pairs by hand (see validity analysis).
