# RQ3: cross-model agreement and task ambiguity (sample s00)

Script: `rq3_agreement.py` (offline; command in its docstring). Tables: `tables/`. Hand-check sheet: `ambiguity_examples.md`.
Data: 100 s00 papers x 6 models x 6 criteria = 600 records (6 model directories x 100 papers), 3,600 answers, 3,585 valid. 15 answers have no verdict (14 Opus refusals, 1 Gemini length failure; all "Failed to parse JSON"). They are treated as **missing**: an item is scored on its remaining 5 answers (15 items have n=5, 585 have n=6); no item has fewer than 2. Fleiss' kappa uses the variable-n form of P_i; all-valid agreement means all valid answers match. Restricting to complete 6-answer items changes kappa by <= 0.007 (`headline.csv`, `*_6valid_only`). Cohen's kappa uses items where both models are valid. 95% CIs: cluster bootstrap over the 100 papers, 2000 reps, seed 20260101. Weighted = sampling weights from `selection_table.csv` (sum 647); headline numbers are unweighted.

## Headline (600 items; 100 per criterion)

| Scope | Fleiss kappa [95% CI] | weighted | All-valid agreement [95% CI] | weighted | Mean pairwise agree | P(true) |
|---|---|---|---|---|---|---|
| C1 original research | 0.959 [0.902, 1.000] | 0.981 | 0.970 [0.930, 1.000] | 0.985 | 0.988 | 0.82 |
| C2 AD-focused | 0.898 [0.818, 0.962] | 0.904 | 0.920 [0.870, 0.970] | 0.923 | 0.967 | 0.79 |
| C3 human n>=50 (3 classes) | 0.973 [0.943, 0.995] | 0.977 | 0.960 [0.920, 0.990] | 0.971 | 0.983 | 0.43 |
| C4 protein biomarkers | 0.946 [0.900, 0.982] | 0.965 | 0.940 [0.890, 0.980] | 0.962 | 0.980 | 0.75 |
| C5 animal/cell | 0.911 [0.834, 0.970] | 0.933 | 0.930 [0.880, 0.980] | 0.943 | 0.969 | 0.78 |
| C6 blood biomarker | 0.966 [0.928, 0.993] | 0.962 | 0.960 [0.920, 0.990] | 0.955 | 0.984 | 0.38 |
| **Overall (pooled)** | **0.955 [0.941, 0.970]** | 0.963 | **0.947 [0.928, 0.963]** | 0.956 | 0.978 | 0.66 |

Agreement is near ceiling: 568 of 600 items (94.7%) are unanimous. Only 32 items have any disagreement, so per-criterion CIs are wide and criterion rankings (C2 and C5 lowest, C3 and C6 highest) are tentative. Kappa for C1 is bounded by prevalence (82% true), but all-valid agreement tells the same story.

Majority strength (`majority_strength.csv`): of the 585 six-answer items, 556 are 6-0, 20 are 5-1, 8 are 4-2 (C2 3, C3 2, C5 2, C1 1) and 1 is 3-3 (C5). Of the 15 five-answer items, 12 are 5-0, 2 are 4-1 and 1 is 3-2. Disagreement is overwhelmingly a single dissenter (22 of 32 items).

## Model-pair agreement (heatmap data: `pairwise_kappa_matrix_pooled.csv`, long form `pairwise_cohen.csv`)

Pooled Cohen's kappa ranges from **0.943 (Opus-Qwen, 97.3% agree) to 0.969 (Gemini-DeepSeek, 98.5%)**. Next lowest: Gemini-Qwen 0.945, Opus-Kimi 0.947, DeepSeek-Qwen 0.948. Next highest: Qwen-Kimi 0.966, Opus-DeepSeek and GPT-DeepSeek 0.964-0.965. All 15 pairs lie within a 0.026 band; there is no model family structure worth interpreting. Per-criterion pair kappas are in the CSV (small n: some are undefined or unstable when two models never disagree on a criterion).

## Which models dissent (leave-one-out, `model_dissent_loo.csv`)
Rate at which a model's verdict differs from the strict plurality of the other five: Qwen 1.8% [0.8, 2.8], Opus 1.5%, Kimi 1.5%, GPT 1.0%, Gemini 1.0%, DeepSeek 0.8%. Lone dissent against five agreeing models: 3-5 items per model. CIs overlap, so **no model is a clear outlier**; Qwen is nominally highest.

## Verdict confusion, criterion_3 (`confusion_pairs.csv`, unordered model pairs on the same item, 1,495 pairs)
| | true | false | not_applicable |
|---|---|---|---|
| true | 637 | 13 | 8 |
| false | | 326 | 5 |
| not_applicable | | | 506 |

False-vs-not_applicable confusion is rare (5 pairs, 0.3%), even rarer than true-vs-false (13) or true-vs-n/a (8). C3 Fleiss kappa is **0.973 with three classes and 0.971 with false and not_applicable merged** (all-valid 0.960 vs 0.970), so the three-way scheme is not causing disagreement. Verdict shares per model are nearly identical (n/a 33-35%; `verdict_distribution.csv`).

## Ambiguity vs unreliability

**Rule** (no LLM judge; matched evidence spans only). Let S be the union of character spans of an answer's matched quotes and J the character Jaccard of two answers that both cite. A *dissenter* is a model whose verdict differs from the unique plurality verdict. With Jmax the largest J between the dissenter and any plurality model:
- **ambiguity**: Jmax >= tau, the models quote largely the same text but conclude differently;
- **unreliability**: both sides cite but Jmax < tau, the models rest on different evidence;
- **indeterminate**: the dissenter, or every plurality model, cites nothing.
The same rule on the max J over all cross-verdict pairs gives an item-level class (also covers a 3-3 tie). Within-model instability from RQ2 level 1 is reported separately, not inside the rule.

**tau = 0.5.** The threshold is set by the cross-criterion baseline (`overlap_reference.csv`): among cross-model pairs citing for the same paper but different criteria, J has mean 0.10 and 95th percentile 0.47 (90th: 0.35). tau is that 95th percentile rounded up, so a "different criterion" pair would be called ambiguity under 5% of the time. Same-item cross-model pairs have mean J 0.40 (median 0.33; the 90th percentile is 1.0, i.e. identical spans). RQ2 level 2 found same-item self-overlap 0.64 against a 0.11 baseline; the cross-model baseline here (0.10) matches it, but cross-model overlap (0.40) is lower than within-model overlap (0.64), so 0.5 is stricter than "typical" same-item overlap and tilts the split toward unreliability. Because the baseline is heavy-tailed (shared abstract/method sentences), a lower tau is defensible; the sensitivity is reported rather than hidden.

**Results** (32 disagreement items, 40 dissent events; one 3-3 item has no dissenter and enters only the item-level split):

| | Ambiguity | Unreliability | Indeterminate | n |
|---|---|---|---|---|
| Dissent-level, overall | 6 (15%) [2, 30] | 32 (80%) [64, 94] | 2 (5%) [0, 14] | 40 |
| Item-level, overall | 4 (12.5%) | 26 (81%) | 2 (6%) | 32 |
| C1 / C2 / C3 / C4 / C5 / C6 (dissent) | 0 / 3 / 2 / 0 / 0 / 1 | 4 / 7 / 3 / 6 / 8 / 4 | 0 / 1 / 1 / 0 / 0 / 0 | 4 / 11 / 6 / 6 / 8 / 5 |
| Opus / GPT / Gemini / DeepSeek / Qwen / Kimi (dissent) | 3 / 0 / 0 / 1 / 1 / 1 | 5 / 5 / 5 / 3 / 7 / 7 | 0 / 0 / 0 / 0 / 2 / 0 | 8 / 5 / 5 / 4 / 10 / 8 |

Sensitivity of dissent-level counts (ambiguity / unreliability / indeterminate), `ambiguity_tau_sensitivity.csv`: tau 0.1: 24/14/2; 0.2: 17/21/2; 0.3: 12/26/2; 0.5: 6/32/2; overlap coefficient |A&B|/min(|A|,|B|) >= 0.5 (insensitive to quote length): 14/24/2. So **unreliability is the larger class for every tau >= 0.2, but the ambiguity share ranges from 15% to 35%** depending on the overlap measure, and the order reverses only at tau <= 0.1, where almost any shared passage counts as ambiguity. Ambiguity events concentrate in C2 (AD focus) and C3 (cohort-size counting), which fits the borderline reasons the models themselves state (composite ADRD outcome; whether to sum two cohorts). Opus accounts for 3 of 6 ambiguity events, usually in cases where it flags a "borderline" call.

**Within-model instability** (RQ2 level 1, only 25 of the 100 papers, so 10 dissent events): dissenters classed unreliability were non-unanimous across their own six draws in 3 of 8 cases (37.5%), versus 2% of all level-1 items on these papers; the single ambiguity dissenter was unanimous. This supports, weakly, the reading that unreliability dissents are partly sampling noise; it is far too few events to test.

## Caveats
- There are **no gold labels**: the split says why models differ, not who is right. Several "unreliability" cases are one model citing a narrow, defensible reading (e.g. PMID 38960679 C3, 486 ADNI vs 11 healthy subjects).
- Jaccard is length-sensitive: a dissenter quoting one sentence out of the majority's three scores low although it is inside the majority's evidence (see the [borderline] examples). The overlap-coefficient variant addresses this.
- Models can cite different passages that state the same fact; "different evidence" is therefore an upper bound on true evidence disagreement (see the level-2 validity sample).
- Only 32 disagreement items from 100 papers: the split and per-model/per-criterion shares are descriptive, with wide CIs. Kappa has a ceiling effect (CI upper bounds hit 1.000 for C1).
- Missing answers are not imputed. Opus has 14 of the 15 and is slightly under-represented in tied items. s00 is a stratified sample, so the unweighted figures describe the sample; weighted values (pool of 647) are close (0.963 / 0.956).
- The hand-check sheet has only 4 examples that are "ambiguity" under the primary rule (distinct items); 6 more [borderline] ones (0.3 <= J < 0.5) fill the quota. Rule validation is therefore pending the user's labels.

## Draft for the paper (Results, "Cross-model agreement and task ambiguity")

```latex
\subsection{Cross-model agreement and task ambiguity}
\label{sec:res-agree}

Across the 100 papers of sample s00 and the six models, the models agreed almost
completely: Fleiss' $\kappa$ was \prelim{0.955} (95\% CI \prelim{0.941--0.970}) over the
600 (paper, criterion) items, and all valid answers matched on \prelim{94.7\%} of items
(\prelim{92.8--96.3\%}); mean pairwise agreement was \prelim{97.8\%}. Agreement varied
little by criterion, from $\kappa=$ \prelim{0.898} (criterion 2, AD focus) to \prelim{0.973}
(criterion 3, human sample size; Table~\ref{tab:agree}). Pairwise Cohen's $\kappa$ ranged only
from \prelim{0.943} to \prelim{0.969}, and no model was a clear outlier: each differed from
the plurality of the other five on \prelim{0.8--1.8\%} of its answers. Confusion between
\texttt{false} and \texttt{not\_applicable} on criterion 3 was rare (\prelim{5} of
\prelim{1,495} model pairs), and merging the two classes left $\kappa$ unchanged
(\prelim{0.971} vs \prelim{0.973}). Fifteen answers (14 refusals, 1 length failure) had no
verdict and were treated as missing.

Only \prelim{32} items had any disagreement. For each dissenting answer we compared its cited
spans with those of the majority (character Jaccard $J$; threshold $0.5$, the 95th percentile
of the overlap between different criteria on the same paper). \prelim{15\%} of the
\prelim{40} dissents cite largely the same text as the majority (ambiguity), \prelim{80\%}
cite different evidence (unreliability), and \prelim{5\%} rest on empty evidence. The ambiguity
share is sensitive to the threshold and overlap measure (\prelim{15--35\%}), but unreliability
stays larger for any $J\ge0.2$. Ambiguous cases concentrate in criteria 2 and 3. These
shares describe why models differ, not which is correct.

\begin{table}[t]
\centering\small
\caption{Cross-model agreement, sample s00 (6 models, 100 papers). \prelim{Preliminary}: no
expert labels. 95\% CIs by cluster bootstrap over papers.}
\label{tab:agree}
\begin{tabular}{@{}lrrr@{}}
\toprule
Criterion & Fleiss $\kappa$ [95\% CI] & All-valid agreement & Dissents amb./unrel./indet. \\
\midrule
1 Original research & \prelim{0.959} [0.902, 1.000] & \prelim{97.0\%} & \prelim{0/4/0} \\
2 AD focus          & \prelim{0.898} [0.818, 0.962] & \prelim{92.0\%} & \prelim{3/7/1} \\
3 Human $n\ge50$    & \prelim{0.973} [0.943, 0.995] & \prelim{96.0\%} & \prelim{2/3/1} \\
4 Protein biomarker & \prelim{0.946} [0.900, 0.982] & \prelim{94.0\%} & \prelim{0/6/0} \\
5 Animal / cell     & \prelim{0.911} [0.834, 0.970] & \prelim{93.0\%} & \prelim{0/8/0} \\
6 Blood biomarker   & \prelim{0.966} [0.928, 0.993] & \prelim{96.0\%} & \prelim{1/4/0} \\
\midrule
Overall             & \prelim{0.955} [0.941, 0.970] & \prelim{94.7\%} & \prelim{6/32/2} \\
\bottomrule
\end{tabular}
\end{table}
```
