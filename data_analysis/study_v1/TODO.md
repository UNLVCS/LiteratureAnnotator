# study_v1 open items

## RQ2 (self-consistency)
- [ ] Hand-read the 60 same-verdict reason pairs flagged as contradictions
      (`synthetic-data-v3/study_v1/study_nli_pairs.parquet`, label == contradiction).
      In the validity test both flagged same-item pairs were false alarms, so the
      0.44% headline may drop. Update the `\pending{}` in the paper's Justification paragraph.
- [ ] Level 3 per-model / per-criterion contradiction rates and relaxed clusters with
      paper-clustered bootstrap CIs, as a reproducible script in
      `data_analysis/study_v1/rq2/level3/` (inputs: `study_semantic_entropy.parquet`,
      `study_nli_pairs.parquet`; validity test: `study_v1/justification_test/`).

## Deferred to v2
- RQ4 (expert labels; does uncertainty predict error).
- Faithfulness across resampling (do unmatched quotes recur across draws).
