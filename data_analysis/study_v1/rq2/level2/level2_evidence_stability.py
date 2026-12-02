#!/usr/bin/env python
"""RQ2 Level 2 (basis consistency / "evidence stability"). Offline, no LLM/MinIO access.

Run from the worktree root:
  UV_CACHE_DIR=/tmp/la-step0-uv uv run --offline --no-project --python 3.12 \
    --with pandas --with pyarrow --with numpy python -I \
    data_analysis/study_v1/rq2/level2/level2_evidence_stability.py

Unit: item = (pmid, criterion, model) over the 25 resample papers, draws s00..s05 (errors dropped).
Per item, over all pairs of valid draws:
  presence_agree : share of pairs agreeing on cited (>=1 matched quote) vs not cited
  span_jaccard   : mean Jaccard of covered character sets, pairs where both draws cite (NA if none)
  section_jaccard: same, on sets of `section` values
  span_jaccard_sv: span Jaccard restricted to pairs with the same verdict
  span_any       : span Jaccard over pairs where >=1 draw cites (cite-vs-empty counts as 0)
Baseline (cross-criterion): for each item, mean Jaccard between its draws and draws of the
other 5 criteria (same paper and model), both citing. Aggregates: mean over items, 95% CI by
cluster bootstrap over papers (2000 reps, seed 20260101). Validity sample: seed 7.
"""
from __future__ import annotations

import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data_analysis/study_v1/rq2/level2"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
LOGS = ROOT / "logs"
if not LOGS.exists():  # logs may live in the main checkout
    LOGS = Path("/home/abreham/research/LiteratureAnnotator/logs")
MODELS = {
    "anthropic_claude-opus-5.5": "Opus 5.5",
    "openai_gpt-6.2-sol": "GPT-6.2-sol",
    "google_gemini-4-carbon": "Gemini 4-carbon",
    "deepseek_deepseek-v4.1-flash-1017": "DeepSeek v4.1 Flash",
    "qwen_qwen3.8-max-0902": "Qwen 3.8 Max",
    "moonshotai_kimi-k3.1-pro": "Kimi K3.1 Pro",
}
ORDER = list(MODELS.values())
CRITS = [f"criterion_{i}" for i in range(1, 7)]
PMIDS = [l.strip() for l in (ROOT / "study_v1/selection/study_v1_resample_pmids.txt").read_text().split() if l.strip()]
NB, SEED = 2000, 20260101
MEASURES = ["presence_agree", "span_jaccard", "section_jaccard", "span_jaccard_sv", "span_any",
            "base_span", "base_section"]


def load():
    rows = []
    for slug, label in MODELS.items():
        for k in range(6):
            d = LOGS / f"results_batch_{slug}__study_v1_s0{k}"
            for pmid in PMIDS:
                f = d / f"{pmid}.json"
                if not f.exists():
                    continue
                rec = json.loads(f.read_text())
                for r in rec["criteria_results"]:
                    if r.get("error"):
                        continue
                    c = r["criterion"]
                    resp = r.get("response") or {}
                    sat = (resp.get(c) or {}).get("satisfied") if isinstance(resp, dict) else None
                    ev = r.get("evidence") or []
                    m = [e for e in ev if e.get("matched") and e.get("start") is not None]
                    cov = set()
                    for e in m:
                        cov.update(range(e["start"], e["end"]))
                    rows.append(dict(model=label, pmid=pmid, criterion=c, draw=k, satisfied=sat,
                                     n_quotes=len(ev), n_unmatched=len(ev) - len(m),
                                     cites=len(m) > 0, cov=frozenset(cov),
                                     secs=frozenset(e["section"] for e in m if e.get("section")),
                                     quotes=[(e["quote"], e.get("section")) for e in m]))
    return pd.DataFrame(rows)


def jac(a, b):
    u = len(a | b)
    return len(a & b) / u if u else np.nan


def item_metrics(df):
    out = []
    for (model, pmid), g in df.groupby(["model", "pmid"]):
        recs = {c: gg.to_dict("records") for c, gg in g.groupby("criterion")}
        for c in CRITS:
            ds = recs.get(c, [])
            n = len(ds)
            if n < 2:
                continue
            pairs = list(itertools.combinations(ds, 2))
            both = [(a, b) for a, b in pairs if a["cites"] and b["cites"]]
            anyc = [(a, b) for a, b in pairs if a["cites"] or b["cites"]]
            sp = [jac(a["cov"], b["cov"]) for a, b in both]
            se = [jac(a["secs"], b["secs"]) for a, b in both]
            sv = [jac(a["cov"], b["cov"]) for a, b in both if a["satisfied"] == b["satisfied"]]
            sa = [jac(a["cov"], b["cov"]) if (a["cites"] and b["cites"]) else 0.0 for a, b in anyc]
            bs, be = [], []
            for c2, ds2 in recs.items():
                if c2 == c:
                    continue
                for a in ds:
                    for b in ds2:
                        if a["cites"] and b["cites"]:
                            bs.append(jac(a["cov"], b["cov"]))
                            be.append(jac(a["secs"], b["secs"]))
            mn = lambda x: float(np.mean(x)) if x else np.nan
            out.append(dict(model=model, pmid=pmid, criterion=c, n_draws=n, n_pairs=len(pairs),
                            n_empty=sum(not d["cites"] for d in ds),
                            n_true=sum(d["satisfied"] is True for d in ds),
                            n_unmatched=sum(d["n_unmatched"] for d in ds),
                            presence_agree=np.mean([a["cites"] == b["cites"] for a, b in pairs]),
                            n_cite_pairs=len(both), span_jaccard=mn(sp), section_jaccard=mn(se),
                            n_sv_pairs=len(sv), span_jaccard_sv=mn(sv),
                            n_any_pairs=len(anyc), span_any=mn(sa),
                            n_base_pairs=len(bs), base_span=mn(bs), base_section=mn(be)))
    return pd.DataFrame(out)


def boot(items, by, rng_seed=SEED):
    """Mean of each measure per group, CI by cluster bootstrap over papers."""
    res = []
    papers = np.array(sorted(items.pmid.unique()))
    rng = np.random.default_rng(rng_seed)
    W = rng.multinomial(len(papers), np.ones(len(papers)) / len(papers), size=NB).astype(float)
    pidx = {p: i for i, p in enumerate(papers)}
    items = items.assign(_p=items.pmid.map(pidx))
    groups = [((), items)] if not by else items.groupby(by)
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key)) if by else {}
        row["n_items"] = len(g)
        row["n_empty_draw_share"] = g.n_empty.sum() / g.n_draws.sum()
        for m in MEASURES + ["diff_span_vs_base"]:
            if m == "diff_span_vs_base":
                v = g.span_jaccard - g.base_span
            else:
                v = g[m]
            ok = v.notna().values
            vals = v.fillna(0).values
            s = np.bincount(g._p.values, weights=vals * ok, minlength=len(papers))
            c = np.bincount(g._p.values, weights=ok.astype(float), minlength=len(papers))
            row[f"{m}_n"] = int(ok.sum())
            if ok.sum() == 0:
                row[m] = row[f"{m}_lo"] = row[f"{m}_hi"] = np.nan
                continue
            row[m] = s.sum() / c.sum()
            den = W @ c
            with np.errstate(invalid="ignore", divide="ignore"):
                est = (W @ s) / den
            row[f"{m}_lo"], row[f"{m}_hi"] = np.nanpercentile(est, [2.5, 97.5])
        res.append(row)
    return pd.DataFrame(res)


def validity_sample(df, n_total=50, seed=7):
    rng = np.random.default_rng(seed)
    cand = []
    for (model, pmid, c), g in df.groupby(["model", "pmid", "criterion"]):
        ds = g.to_dict("records")
        for a, b in itertools.combinations(ds, 2):
            if a["cites"] and b["cites"]:
                j = jac(a["cov"], b["cov"])
                if j < 0.2:
                    cand.append(dict(model=model, pmid=pmid, criterion=c, draw_a=a["draw"], draw_b=b["draw"],
                                     span_jaccard=round(j, 3), verdict_a=a["satisfied"], verdict_b=b["satisfied"],
                                     sections_a=" | ".join(sorted(a["secs"])), sections_b=" | ".join(sorted(b["secs"])),
                                     quotes_a=" || ".join(q for q, _ in a["quotes"]),
                                     quotes_b=" || ".join(q for q, _ in b["quotes"])))
    cd = pd.DataFrame(cand)
    if cd.empty:
        return cd, 0
    per = int(np.ceil(n_total / cd.model.nunique()))
    parts = []
    for m, g in cd.groupby("model"):
        parts.append(g.iloc[rng.permutation(len(g))[:per]])
    s = pd.concat(parts)
    s = s.iloc[rng.permutation(len(s))[:n_total]].sort_values(["model", "pmid", "criterion"])
    s["human_label"] = ""  # allowed: same_fact_elsewhere / different_basis
    return s.reset_index(drop=True), len(cd)


def main():
    df = load()
    df.drop(columns=["cov", "secs", "quotes"]).to_csv(TAB / "draw_level_summary.csv", index=False)
    items = item_metrics(df)
    items.to_csv(TAB / "item_level.csv", index=False)
    print("draws", len(df), "items", len(items))
    boot(items, ["model"]).pipe(lambda t: t.set_index("model").loc[ORDER].reset_index()).to_csv(TAB / "agg_by_model.csv", index=False)
    boot(items, ["criterion"]).to_csv(TAB / "agg_by_criterion.csv", index=False)
    boot(items, ["model", "criterion"]).to_csv(TAB / "agg_by_model_criterion.csv", index=False)
    boot(items, []).to_csv(TAB / "agg_overall.csv", index=False)
    # empty-evidence strata: items with no empty draws vs some empty
    items["empty_stratum"] = np.where(items.n_empty == 0, "no_empty_draws",
                                      np.where(items.n_empty == items.n_draws, "all_empty", "mixed"))
    boot(items, ["empty_stratum"]).to_csv(TAB / "agg_by_empty_stratum.csv", index=False)
    # verdict-stability strata
    items["verdict_stratum"] = np.where(items.n_true.isin([0]) | (items.n_true == items.n_draws), "unanimous", "split")
    boot(items, ["verdict_stratum"]).to_csv(TAB / "agg_by_verdict_stratum.csv", index=False)
    s, ncand = validity_sample(df)
    s.to_csv(OUT / "validity_sample.csv", index=False)
    print("validity candidates", ncand, "sampled", len(s))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = ["n_items", "n_empty_draw_share", "presence_agree", "span_jaccard", "span_jaccard_sv", "section_jaccard",
            "base_span", "base_section", "span_any", "diff_span_vs_base"]
    for f in ["agg_overall", "agg_by_model", "agg_by_criterion", "agg_by_empty_stratum", "agg_by_verdict_stratum"]:
        print(f); print(pd.read_csv(TAB / f"{f}.csv").round(3).iloc[:, :1 + len(cols)].to_string())
    t = pd.read_csv(TAB / "agg_by_model.csv")
    print(t[["model"] + [f"{m}{x}" for m in ["span_jaccard", "base_span", "diff_span_vs_base"] for x in ["_lo", "_hi"]]].round(3))


if __name__ == "__main__":
    main()
