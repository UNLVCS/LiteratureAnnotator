"""RQ2 Level 1: verdict (decision) consistency across repeated draws.

Run from the repo root (offline, no API / MinIO):
  UV_CACHE_DIR=/tmp/la-step0-uv uv run --offline --no-project --python 3.12 \
    --with pandas --with pyarrow --with numpy python -I \
    data_analysis/study_v1/rq2/level1/level1_verdict_consistency.py

Data: 25 resample PMIDs x 6 models x 6 criteria x draws s00..s05 (local logs/ copies).
Item = (pmid, criterion, model). Errored / unparsed draws are dropped (n = valid draws).
Entropy = Shannon entropy (nats) of the verdict distribution (as weak_supervision/entropy.py).
criterion_3 additionally has a binary version: false and not_applicable -> "not_satisfied"
(columns *_bin; identical to the primary columns for other criteria).
Outlier: s00 verdict differs from the mode of s01..s05 (valid ones); if the other draws
tie, s00 is an outlier only if it matches none of the tied modes. Needs s00 valid and
>=1 other valid draw; otherwise NaN (excluded from that share's denominator).
CIs: cluster bootstrap over papers (resample 25 papers with replacement), 2000 reps,
seed 20260101, percentile 95% interval; aggregate = ratio of sums over resampled papers.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LOGS = ROOT / "logs"
PMIDS = [p.strip() for p in (ROOT / "study_v1/selection/study_v1_resample_pmids.txt").read_text().split() if p.strip()]
MODELS = {
    "opus-5.5": "anthropic_claude-opus-5.5", "gpt-6.2-sol": "openai_gpt-6.2-sol",
    "gemini-4-carbon": "google_gemini-4-carbon", "deepseek-v4.1-flash": "deepseek_deepseek-v4.1-flash-1017",
    "qwen3.8-max": "qwen_qwen3.8-max-0902", "kimi-k3.1-pro": "moonshotai_kimi-k3.1-pro",
}
CRITERIA = [f"criterion_{i}" for i in range(1, 7)]
NREP, SEED = 2000, 20260101


def entropy(counts):
    n = sum(counts)
    return float(-sum(c / n * np.log(c / n) for c in counts if c)) + 0.0


def verdict(ans):
    if ans.get("error"):
        return None
    r = ans.get("response")
    if not isinstance(r, dict):
        return None
    s = (r.get(ans["criterion"]) or {}).get("satisfied")
    if isinstance(s, bool):
        return "true" if s else "false"
    if s == "not_applicable":
        return "not_applicable"
    return None


def stats(draws):
    """draws: list of (sample_idx, verdict). Returns dict of measures."""
    vals = [v for _, v in draws]
    c = Counter(vals)
    n = len(vals)
    top = max(c.values())
    modes = sorted(k for k, v in c.items() if v == top)
    out = dict(n=n, entropy=entropy(list(c.values())), unanimous=int(len(c) == 1),
               flips=n - top, mode=modes[0] if len(modes) == 1 else "tie", mode_tie=int(len(modes) > 1))
    s0 = [v for i, v in draws if i == 0]
    oth = Counter(v for i, v in draws if i != 0)
    if s0 and oth:
        t = max(oth.values())
        om = {k for k, v in oth.items() if v == t}
        out["outlier"] = float(s0[0] not in om)
    else:
        out["outlier"] = np.nan
    return out, c


def main():
    rows, dropped = [], 0
    for m, slug in MODELS.items():
        for pm in PMIDS:
            per = {c: [] for c in CRITERIA}
            for k in range(6):
                f = LOGS / f"results_batch_{slug}__study_v1_s0{k}" / f"{pm}.json"
                if not f.exists():
                    dropped += 6
                    continue
                for a in json.loads(f.read_text())["criteria_results"]:
                    v = verdict(a)
                    if v is None:
                        dropped += 1
                    else:
                        per[a["criterion"]].append((k, v))
            for c in CRITERIA:
                if not per[c]:
                    continue
                st, cnt = stats(per[c])
                binar = [(i, "not_satisfied" if v in ("false", "not_applicable") else v) for i, v in per[c]] if c == "criterion_3" else per[c]
                sb, _ = stats(binar)
                rows.append(dict(pmid=pm, criterion=c, model=m, n=st["n"],
                                 n_true=cnt.get("true", 0), n_false=cnt.get("false", 0), n_not_applicable=cnt.get("not_applicable", 0),
                                 mode=st["mode"], mode_tie=st["mode_tie"], entropy=st["entropy"], unanimous=st["unanimous"], flips=st["flips"],
                                 outlier_s00=st["outlier"], mode_bin=sb["mode"], entropy_bin=sb["entropy"], unanimous_bin=sb["unanimous"],
                                 flips_bin=sb["flips"], outlier_s00_bin=sb["outlier"]))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "tables/items.csv", index=False)
    print(f"items={len(df)} (expected 900); dropped draws/answers={dropped}; n dist={df.n.value_counts().sort_index().to_dict()}; min n={df.n.min()}")

    rng = np.random.default_rng(SEED)
    pidx = {p: i for i, p in enumerate(PMIDS)}
    W = rng.multinomial(len(PMIDS), np.ones(len(PMIDS)) / len(PMIDS), size=NREP)  # paper weights per rep
    metrics = ["entropy", "unanimous", "outlier_s00", "entropy_bin", "unanimous_bin", "outlier_s00_bin"]

    def agg(g):
        res = {"n_items": len(g), "mean_n": g.n.mean()}
        pi = g.pmid.map(pidx).values
        for mt in metrics:
            x = g[mt].values
            ok = ~np.isnan(x)
            num = np.bincount(pi[ok], weights=x[ok], minlength=len(PMIDS))
            den = np.bincount(pi[ok], minlength=len(PMIDS)).astype(float)
            pt = num.sum() / den.sum() if den.sum() else np.nan
            bn, bd = W @ num, W @ den
            with np.errstate(invalid="ignore", divide="ignore"):
                r = bn / bd
            lo, hi = np.nanpercentile(r, [2.5, 97.5])
            res.update({mt: pt, mt + "_lo": lo, mt + "_hi": hi})
            if mt.startswith("outlier"):
                res[mt + "_denom"] = int(den.sum())
        return pd.Series(res)

    def table(keys, name):
        t = df.groupby(keys).apply(agg, include_groups=False).reset_index()
        t.to_csv(HERE / f"tables/{name}.csv", index=False)
        return t
    pm = table(["model"], "per_model")
    pc = table(["criterion"], "per_criterion")
    mc = table(["model", "criterion"], "model_by_criterion")
    ov = agg(df)
    pd.DataFrame([ov]).to_csv(HERE / "tables/overall.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("OVERALL\n", ov.round(3).to_string())
    print(pm.round(3).to_string()); print(pc.round(3).to_string())
    print(mc[["model", "criterion", "entropy", "unanimous", "outlier_s00", "unanimous_bin"]].round(2).to_string())


if __name__ == "__main__":
    main()
