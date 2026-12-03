#!/usr/bin/env python
"""RQ3: cross-model agreement and task ambiguity (sample s00 only). Offline, no LLM/MinIO access.

Run from the worktree root:
  UV_CACHE_DIR=/tmp/la-step0-uv uv run --offline --no-project --python 3.12 \
    --with pandas --with pyarrow --with numpy python -I \
    data_analysis/study_v1/rq3/rq3_agreement.py

Data: 100 s00 papers x 6 models x 6 criteria = 3600 answers (logs/results_batch_<slug>__study_v1_s00).
Verdict = criteria_results[i].response[criterion].satisfied (true / false / "not_applicable", the last only
valid for criterion_3). Answers with `error` (14 Opus refusals, 1 Gemini length failure) are MISSING: the item
(paper, criterion) is scored on its remaining valid answers (n_valid 5 or 6); items with < 2 valid answers are
dropped (none occur). Cohen's kappa for a pair uses only items where both models are valid.

Measures (item = (paper, criterion), n = valid answers, n_j = count of verdict j):
  P_i      = sum_j n_j (n_j - 1) / (n (n - 1))     mean pairwise agreement of the item
  Fleiss   = (Pbar - Pe) / (1 - Pe), Pbar = mean P_i, Pe = sum_j p_j^2, p_j = pooled verdict share
             (the usual formula with P_i defined for variable n; equals Fleiss 1971 when n is constant)
  all-valid agreement = share of items whose valid answers all match (= "all six" when n = 6)
  Weighted versions use the paper's sampling weight (selection_table.csv, sums to 647 over the 100 papers).
  "overall" pools all 600 items (verdict classes pooled); it is not a mean of per-criterion kappas.
CIs: cluster bootstrap over papers (2000 reps, seed 20260101, percentile 95%), unweighted estimates.

Ambiguity vs unreliability (rule in RQ3_RESULTS.md). Evidence set S = union of char spans [start, end) of an
answer's matched quotes. J = char Jaccard(S_a, S_b) of two answers that both cite.
  dissent-level: a dissenter d has a verdict different from the unique plurality verdict; compare with every
    plurality-verdict model m, Jmax = max_m J(d, m).
      ambiguity     : Jmax >= TAU            (same text cited, read differently)
      unreliability : both cite, Jmax < TAU  (different evidence)
      indeterminate : d cites nothing, or no plurality model cites anything
  item-level (also covers ties such as 3-3): same rule on the max J over all cross-verdict model pairs.
TAU = 95th percentile of the cross-criterion cross-model overlap baseline (compute_tau), rounded up to .05;
sensitivity at other values. Within-model instability (RQ2 level 1 items.csv, 25 papers) is reported as extra
evidence, not part of the rule.
"""
from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data_analysis/study_v1/rq3"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
LOGS = ROOT / "logs"
if not LOGS.exists():
    LOGS = Path("/home/abreham/research/LiteratureAnnotator/logs")
MODELS = {
    "anthropic_claude-opus-5.5": "Opus 5.5",
    "openai_gpt-6.2-sol": "GPT-6.2-sol",
    "google_gemini-4-carbon": "Gemini 4-carbon",
    "deepseek_deepseek-v4.1-flash-1017": "DeepSeek v4.1 Flash",
    "qwen_qwen3.8-max-0902": "Qwen 3.8 Max",
    "moonshotai_kimi-k3.1-pro": "Kimi K3.1 Pro",
}
L1_NAME = {"Opus 5.5": "opus-5.5", "GPT-6.2-sol": "gpt-6.2-sol", "Gemini 4-carbon": "gemini-4-carbon",
           "DeepSeek v4.1 Flash": "deepseek-v4.1-flash", "Qwen 3.8 Max": "qwen3.8-max",
           "Kimi K3.1 Pro": "kimi-k3.1-pro"}
ORDER = list(MODELS.values())
CRITS = [f"criterion_{i}" for i in range(1, 7)]
CLASSES = ["true", "false", "not_applicable"]
KS = ["ambiguity", "unreliability", "indeterminate"]
PMIDS = [l.strip() for l in (ROOT / "study_v1/selection/study_v1_s00_pmids.txt").read_text().split() if l.strip()]
PIDX = {p: i for i, p in enumerate(PMIDS)}
NB, SEED = 2000, 20260101
TAU_SENS = [0.0, 0.1, 0.2, 0.3, 0.5]


# ----------------------------------------------------------------------------- loading
def vstr(v):
    return "true" if v is True else "false" if v is False else str(v)


def load():
    rows, ev, nrec = [], {}, 0
    for slug, label in MODELS.items():
        for pmid in PMIDS:
            rec = json.loads((LOGS / f"results_batch_{slug}__study_v1_s00/{pmid}.json").read_text())
            nrec += 1
            for r in rec["criteria_results"]:
                c = r["criterion"]
                err = bool(r.get("error"))
                resp = r.get("response") or {}
                sat = None if err else (resp.get(c) or {}).get("satisfied")
                evl = r.get("evidence") or []
                m = [e for e in evl if e.get("matched") and e.get("start") is not None]
                cov = set()
                for e in m:
                    cov.update(range(e["start"], e["end"]))
                ev[(pmid, c, label)] = dict(cov=frozenset(cov), quotes=[e["quote"] for e in m],
                                            reason=None if err else (resp.get(c) or {}).get("reason"))
                rows.append(dict(pmid=pmid, criterion=c, model=label, error=err,
                                 verdict=None if err or sat is None else vstr(sat)))
    return pd.DataFrame(rows), ev, nrec


# ----------------------------------------------------------------------------- agreement stats
def item_table(df):
    rows = []
    for (p, c), g in df.groupby(["pmid", "criterion"], sort=False):
        cnt = Counter(g["verdict"].dropna())
        n = sum(cnt.values())
        if n < 2:
            continue
        P = sum(k * (k - 1) for k in cnt.values()) / (n * (n - 1))
        top = cnt.most_common()
        uniq = len(top) == 1 or top[0][1] > top[1][1]
        rows.append(dict(pmid=p, criterion=c, n=n, **{f"n_{k}": cnt.get(k, 0) for k in CLASSES},
                         P=P, all_agree=int(len(cnt) == 1), top=top[0][1],
                         pattern="-".join(str(k) for _, k in top), plurality=top[0][0] if uniq else None))
    return pd.DataFrame(rows)


def paper_stats(items, crit_set, merge_na=False):
    """Per-paper sums: [sum P, n items, n_true/false/na (3), n all-agree, n answers]."""
    S = np.zeros((len(PMIDS), 7))
    for r in items[items.criterion.isin(crit_set)].itertuples():
        i = PIDX[r.pmid]
        if merge_na:
            a, b = r.n_true, r.n_false + r.n_not_applicable
            P = (a * (a - 1) + b * (b - 1)) / (r.n * (r.n - 1))
            cls, allag = [a, b, 0], int(a == 0 or b == 0)
        else:
            P, cls, allag = r.P, [r.n_true, r.n_false, r.n_not_applicable], r.all_agree
        S[i] += [P, 1, *cls, allag, r.n]
    return S


def stats_from(sw):
    """(Fleiss kappa, all-valid agreement, mean pairwise agreement) from summed stats."""
    sP, nI, cls, allag = sw[0], sw[1], sw[2:5], sw[5]
    if nI <= 0:
        return np.nan, np.nan, np.nan
    p = cls / cls.sum()
    pe = float((p ** 2).sum())
    k = np.nan if pe >= 1 - 1e-12 else (sP / nI - pe) / (1 - pe)
    return k, allag / nI, sP / nI


def block(items, crit_set, merge_na, rng, weights):
    S = paper_stats(items, crit_set, merge_na)
    eu = stats_from(S.sum(0))
    ew = stats_from((S * weights[:, None]).sum(0))
    d = np.array([stats_from(S[rng.integers(0, len(PMIDS), len(PMIDS))].sum(0)) for _ in range(NB)], dtype=float)
    return eu, ew, np.nanpercentile(d, 2.5, axis=0), np.nanpercentile(d, 97.5, axis=0), int(S[:, 1].sum())


def cohen(a, b):
    if len(a) == 0:
        return np.nan, np.nan
    po = np.mean(a == b)
    pe = sum(np.mean(a == k) * np.mean(b == k) for k in set(a) | set(b))
    return (np.nan if pe >= 1 - 1e-12 else (po - pe) / (1 - pe)), po


# ----------------------------------------------------------------------------- ambiguity
def jac(a, b):
    u = len(a | b)
    return len(a & b) / u if u else np.nan


def compute_tau(ev):
    """Overlap reference on s00: same-item cross-model pairs vs the cross-criterion cross-model baseline
    (same paper, different criterion, different model); both answers must cite."""
    same, base = [], []
    for p in PMIDS:
        for c in CRITS:
            for m1, m2 in itertools.combinations(ORDER, 2):
                a, b = ev[(p, c, m1)]["cov"], ev[(p, c, m2)]["cov"]
                if a and b:
                    same.append(jac(a, b))
        for c1, c2 in itertools.permutations(CRITS, 2):
            for m1, m2 in itertools.permutations(ORDER, 2):
                a, b = ev[(p, c1, m1)]["cov"], ev[(p, c2, m2)]["cov"]
                if a and b:
                    base.append(jac(a, b))
    return np.array(same), np.array(base)


def classify(j_max, d_cites, maj_cites, tau):
    if not d_cites or not maj_cites:
        return "indeterminate"
    return "ambiguity" if j_max >= tau else "unreliability"


def main():
    df, ev, nrec = load()
    sel = pd.read_csv(ROOT / "study_v1/selection/selection_table.csv", dtype={"pmid": str}).set_index("pmid")
    weights = np.array([float(sel.loc[p, "weight"]) for p in PMIDS])
    nvalid = int(df.verdict.notna().sum())
    print(f"records {nrec}, answers {len(df)}, valid {nvalid}, weight sum {weights.sum():.1f}")
    print("errors by model:", df[df.error].groupby("model").size().to_dict())
    assert nrec == 600 and len(df) == 3600 and nvalid == 3585
    assert set(df[df.criterion != "criterion_3"].verdict.dropna()) <= {"true", "false"}
    items = item_table(df)
    assert len(items) == 600
    items.to_csv(TAB / "items.csv", index=False)

    # ---- verdict distribution per model x criterion
    dist = (df.dropna(subset=["verdict"]).groupby(["criterion", "model", "verdict"]).size()
            .unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0))
    dist["n_valid"] = dist.sum(axis=1)
    for k in CLASSES:
        dist[f"share_{k}"] = (dist[k] / dist["n_valid"]).round(4)
    dist.reset_index().to_csv(TAB / "verdict_distribution.csv", index=False)

    # ---- headline
    rng = np.random.default_rng(SEED)
    rows = []
    specs = [(c, [c], False) for c in CRITS] + [("overall", CRITS, False),
                                                ("criterion_3_merged", ["criterion_3"], True),
                                                ("overall_c3_merged", CRITS, True)]
    for name, cs, merge in specs:
        eu, ew, lo, hi, nI = block(items, cs, merge, rng, weights)
        sub = items[items.criterion.isin(cs)]
        full = paper_stats(sub[sub.n == 6], cs, merge).sum(0)
        k6, a6, _ = stats_from(full)
        rows.append(dict(scope=name, n_items=nI, n_items_6valid=int((sub.n == 6).sum()),
                         prevalence_true=sub.n_true.sum() / sub.n.sum(),
                         fleiss_kappa=eu[0], fleiss_lo=lo[0], fleiss_hi=hi[0], fleiss_kappa_w=ew[0],
                         all_valid_agree=eu[1], all_lo=lo[1], all_hi=hi[1], all_valid_agree_w=ew[1],
                         mean_pairwise_agree=eu[2], pair_lo=lo[2], pair_hi=hi[2], mean_pairwise_agree_w=ew[2],
                         fleiss_kappa_6valid_only=k6, all_agree_6valid_only=a6))
    head = pd.DataFrame(rows)
    head.round(4).to_csv(TAB / "headline.csv", index=False)
    print(head.round(3).to_string())

    # ---- Cohen kappa per pair
    wide = df.pivot_table(index=["pmid", "criterion"], columns="model", values="verdict", aggfunc="first")
    prow = []
    for m1, m2 in itertools.combinations(ORDER, 2):
        for name, cs in [(c, [c]) for c in CRITS] + [("pooled", CRITS), ("criterion_3_merged", ["criterion_3"])]:
            w = wide[wide.index.get_level_values("criterion").isin(cs)][[m1, m2]].dropna()
            a, b = w[m1].values, w[m2].values
            if name == "criterion_3_merged":
                a, b = np.where(a == "true", "true", "not_true"), np.where(b == "true", "true", "not_true")
            k, po = cohen(a, b)
            prow.append(dict(model_a=m1, model_b=m2, scope=name, n_items=len(w), pct_agree=po, cohen_kappa=k))
    pairs = pd.DataFrame(prow)
    pairs.round(4).to_csv(TAB / "pairwise_cohen.csv", index=False)
    pooled = pairs[pairs.scope == "pooled"]
    mat = pd.DataFrame(np.nan, index=ORDER, columns=ORDER)
    matp = mat.copy()
    for r in pooled.itertuples():
        mat.loc[r.model_a, r.model_b] = mat.loc[r.model_b, r.model_a] = r.cohen_kappa
        matp.loc[r.model_a, r.model_b] = matp.loc[r.model_b, r.model_a] = r.pct_agree
    mat.round(4).to_csv(TAB / "pairwise_kappa_matrix_pooled.csv")
    matp.round(4).to_csv(TAB / "pairwise_agree_matrix_pooled.csv")
    print(pooled.sort_values("cohen_kappa")[["model_a", "model_b", "pct_agree", "cohen_kappa"]].round(3).to_string())

    # ---- confusion between verdict values (unordered model pairs on the same item)
    conf = Counter()
    for (p, c), row in wide.iterrows():
        for a, b in itertools.combinations(row.dropna().tolist(), 2):
            conf[(c, *sorted((a, b)))] += 1
    cdf = pd.DataFrame([dict(criterion=c, verdict_a=a, verdict_b=b, n_pairs=n) for (c, a, b), n in sorted(conf.items())])
    cdf["share_of_pairs"] = (cdf.n_pairs / cdf.groupby("criterion").n_pairs.transform("sum")).round(4)
    cdf.to_csv(TAB / "confusion_pairs.csv", index=False)
    print(cdf[cdf.criterion == "criterion_3"].to_string())

    # ---- majority strength
    ms = items.groupby(["criterion", "n", "pattern"]).size().rename("n_items").reset_index()
    ms["share"] = (ms.n_items / ms.groupby("criterion").n_items.transform("sum")).round(4)
    ms.to_csv(TAB / "majority_strength.csv", index=False)

    # ---- leave-one-out dissent
    lo_rows = []
    for (p, c), row in wide.iterrows():
        for m in ORDER:
            if pd.isna(row[m]):
                continue
            top = Counter(row.drop(m).dropna()).most_common()
            strict = len(top) == 1 or top[0][1] > top[1][1]
            lo_rows.append(dict(pmid=p, criterion=c, model=m, verdict=row[m],
                                others_mode=top[0][0] if strict else None, others_unanimous=len(top) == 1))
    lo = pd.DataFrame(lo_rows)
    lo["dissent"] = np.where(lo.others_mode.isna(), np.nan, (lo.verdict != lo.others_mode).astype(float))
    lo["lone_dissent"] = (lo.others_unanimous & (lo.verdict != lo.others_mode)).astype(int)

    def loo_tab(g):
        d = g.dissent.dropna()
        return pd.Series(dict(n=len(g), n_with_clear_majority=len(d), dissent_rate=d.mean(),
                              lone_dissent_n=int(g.lone_dissent.sum()), lone_dissent_rate=g.lone_dissent.sum() / len(g)))

    loo_m = lo.groupby("model").apply(loo_tab, include_groups=False).reindex(ORDER)
    loo_mc = lo.groupby(["criterion", "model"]).apply(loo_tab, include_groups=False)
    cis = {}
    for m in ORDER:
        s = np.zeros((len(PMIDS), 2))
        for r in lo[lo.model == m].dropna(subset=["dissent"]).itertuples():
            s[PIDX[r.pmid]] += (r.dissent, 1)
        rr = np.random.default_rng(SEED)
        dd = [(lambda t: t[0] / t[1])(s[rr.integers(0, len(PMIDS), len(PMIDS))].sum(0)) for _ in range(NB)]
        cis[m] = np.percentile(dd, [2.5, 97.5])
    loo_m["dissent_lo"] = [cis[m][0] for m in ORDER]
    loo_m["dissent_hi"] = [cis[m][1] for m in ORDER]
    loo_m.round(4).to_csv(TAB / "model_dissent_loo.csv")
    loo_mc.round(4).to_csv(TAB / "model_dissent_loo_by_criterion.csv")
    print(loo_m.round(3).to_string())

    # ---- ambiguity vs unreliability
    same, base = compute_tau(ev)
    q = np.percentile(base, [50, 90, 95, 99])
    tau = math.ceil(q[2] * 20 - 1e-9) / 20
    pd.DataFrame(dict(
        measure=["same-item cross-model pairs (both cite)", "cross-criterion cross-model baseline (both cite)"],
        n_pairs=[len(same), len(base)], mean=[same.mean(), base.mean()],
        p05=[np.percentile(same, 5), np.percentile(base, 5)], p50=[np.percentile(same, 50), q[0]],
        p90=[np.percentile(same, 90), q[1]], p95=[np.percentile(same, 95), q[2]],
        p99=[np.percentile(same, 99), q[3]])).round(4).to_csv(TAB / "overlap_reference.csv", index=False)
    print("baseline mean/p50/p90/p95/p99:", base.mean().round(3), q.round(3), "same mean", same.mean().round(3), "TAU", tau)
    taus = sorted(set(TAU_SENS + [tau]))

    l1raw = pd.read_csv(ROOT / "data_analysis/study_v1/rq2/level1/tables/items.csv", dtype={"pmid": str})
    l1 = {(r.pmid, r.criterion, r.model): (r.unanimous, r.entropy) for r in l1raw.itertuples()}

    drows, irows = [], []
    for (p, c), row in wide.iterrows():
        v = row.dropna()
        if v.nunique() < 2:
            continue
        top = Counter(v).most_common()
        plur = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None
        pat = "-".join(str(k) for _, k in top)
        jm, anycite = -1.0, False
        for m1, m2 in itertools.combinations(v.index, 2):
            if v[m1] != v[m2]:
                a, b = ev[(p, c, m1)]["cov"], ev[(p, c, m2)]["cov"]
                if a and b:
                    anycite, jm = True, max(jm, jac(a, b))
        irows.append(dict(pmid=p, criterion=c, pattern=pat, plurality=plur, jmax_cross=jm if anycite else np.nan,
                          **{f"tau{t}": classify(jm, anycite, anycite, t) for t in taus}))
        if plur is None:
            continue
        maj = [m for m in v.index if v[m] == plur]
        for d in v.index:
            if v[d] == plur:
                continue
            a = ev[(p, c, d)]["cov"]
            js = [jac(a, ev[(p, c, m)]["cov"]) for m in maj if a and ev[(p, c, m)]["cov"]]
            maj_cites = any(ev[(p, c, m)]["cov"] for m in maj)
            u = l1.get((p, c, L1_NAME[d]))
            ocs = [len(a & ev[(p, c, m)]["cov"]) / min(len(a), len(ev[(p, c, m)]["cov"]))
                   for m in maj if a and ev[(p, c, m)]["cov"]]
            drows.append(dict(pmid=p, criterion=c, model=d, verdict=v[d], plurality=plur, pattern=pat, n_maj=len(maj),
                              dissenter_cites=bool(a), majority_cites=maj_cites, jmax=max(js) if js else np.nan,
                              ocoef_max=max(ocs) if ocs else np.nan,
                              **{f"tau{t}": classify(max(js) if js else np.nan, bool(a), maj_cites, t) for t in taus},
                              own_unanimous_l1=np.nan if u is None else int(u[0]),
                              own_entropy_l1=np.nan if u is None else u[1]))
    diss, itm = pd.DataFrame(drows), pd.DataFrame(irows)
    diss["cls"], itm["cls"] = diss[f"tau{tau}"], itm[f"tau{tau}"]
    diss.round(4).to_csv(TAB / "dissent_level.csv", index=False)
    itm.round(4).to_csv(TAB / "disagreement_items.csv", index=False)
    print("disagreement items", len(itm), "dissent events", len(diss), "of which in ties/no plurality items:",
          int((itm.plurality.isna()).sum()))

    sp = []
    for lvl, frame, bys in [("dissent", diss, ["criterion", "model"]), ("item", itm, ["criterion"])]:
        groups = [("all", "all", frame)] + [(by, k, g) for by in bys for k, g in frame.groupby(by)]
        for by, key, g in groups:
            r = g["cls"].value_counts()
            sp.append(dict(level=lvl, by=by, key=key, n=len(g), **{k: int(r.get(k, 0)) for k in KS}))
    spd = pd.DataFrame(sp)
    for k in KS:
        spd[f"{k}_share"] = (spd[k] / spd.n).round(3)
    spd["tau"] = tau
    spd.to_csv(TAB / "ambiguity_split.csv", index=False)
    print(spd.to_string())

    # bootstrap CIs for overall shares (dissent- and item-level)
    cirows = []
    for lvl, frame in [("dissent", diss), ("item", itm)]:
        S = np.zeros((len(PMIDS), 3))
        for p, k in zip(frame.pmid, frame.cls):
            S[PIDX[p], KS.index(k)] += 1
        rr = np.random.default_rng(SEED)
        dd = np.array([(lambda t: t / t.sum())(S[rr.integers(0, len(PMIDS), len(PMIDS))].sum(0)) for _ in range(NB)])
        for i, k in enumerate(KS):
            cirows.append(dict(level=lvl, cls=k, share=S.sum(0)[i] / S.sum(), lo=np.percentile(dd[:, i], 2.5),
                               hi=np.percentile(dd[:, i], 97.5)))
    pd.DataFrame(cirows).round(4).to_csv(TAB / "ambiguity_split_ci.csv", index=False)
    print(pd.DataFrame(cirows).round(3).to_string())

    srows = []
    for t in taus:
        r, ri = diss[f"tau{t}"].value_counts(), itm[f"tau{t}"].value_counts()
        srows.append(dict(tau=t, **{f"dissent_{k}": int(r.get(k, 0)) for k in KS}, **{f"item_{k}": int(ri.get(k, 0)) for k in KS}))
    sdf = pd.DataFrame(srows)
    # alternative overlap measure: overlap coefficient |A&B| / min(|A|,|B|) >= 0.5 (not penalised by quote length)
    oc = np.where(diss.dissenter_cites & diss.majority_cites, np.where(diss.ocoef_max >= 0.5, "ambiguity", "unreliability"), "indeterminate")
    r = pd.Series(oc).value_counts()
    sdf.loc[len(sdf)] = dict(tau="ocoef>=0.5", **{f"dissent_{k}": int(r.get(k, 0)) for k in KS})
    sdf.to_csv(TAB / "ambiguity_tau_sensitivity.csv", index=False)
    print(sdf.to_string())

    # within-model instability (extra evidence; 25 papers)
    d1 = diss.dropna(subset=["own_unanimous_l1"])
    ext = d1.groupby("cls").agg(n=("own_unanimous_l1", "size"), own_unstable_n=("own_unanimous_l1", lambda s: int((1 - s).sum())))
    ext["own_unstable_share"] = ext.own_unstable_n / ext.n
    ext.round(3).to_csv(TAB / "dissent_vs_within_model_instability.csv")
    print(ext.round(3).to_string())
    ref = [1 - u[0] for k, u in l1.items() if k[0] in PIDX]
    print("L1 items on s00 papers:", len(ref), "non-unanimous share:", round(float(np.mean(ref)), 3))

    write_examples(diss, ev, wide)


def trunc(s, n=260):
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def write_examples(diss, ev, wide):
    rng = np.random.default_rng(11)
    out = ["# RQ3: 20 disagreement examples for hand checking", "",
           "Auto-selected (seed 11) from the dissent-level classification (`tables/dissent_level.csv`), round-robin over criteria.",
           "The class is the rule's output, not a correctness judgement (there are no gold labels). `J` is the character Jaccard",
           "between the dissenter's matched evidence and the plurality model it overlaps most with. Please mark whether the class",
           "describes what you see: ambiguity = the same text is read differently; unreliability = they cite different evidence.",
           ""]
    n = 0
    base = diss[diss.n_maj >= 2].copy()
    base["iid"] = base.pmid + base.criterion
    used = set()
    plan = [("ambiguity", 10, "ambiguity"), ("unreliability", 10, "unreliability")]
    for cls, k, _ in plan:
        pool = base[(base.cls == cls)].copy()
        # one dissenter per item; ambiguity: highest J first-class, then round-robin over criteria
        pool["r"] = rng.random(len(pool))
        pool = pool.sort_values(["r"]).drop_duplicates("iid")
        pool = pool[~pool.iid.isin(used)]
        picks, crits = [], sorted(pool.criterion.unique())
        while len(picks) < k:
            before = len(picks)
            for c in crits:
                cand = pool[(pool.criterion == c) & ~pool.index.isin([x[0] for x in picks])]
                if len(cand) and len(picks) < k:
                    picks.append((cand.index[0], cand.iloc[0], cls))
            if len(picks) == before:
                break
        used |= {x[1].iid for x in picks}
        if cls == "ambiguity" and len(picks) < k:  # top up with borderline cases (J just under TAU)
            bl = base[(base.cls == "unreliability") & (base.jmax >= 0.3) & ~base.iid.isin(used)]
            bl = bl.sort_values("jmax", ascending=False).drop_duplicates("iid")
            for idx, r in bl.head(k - len(picks)).iterrows():
                picks.append((idx, r, "borderline"))
                used.add(r.iid)
        head = f"## {cls.capitalize()}"
        if cls == "ambiguity":
            head += " (primary rule J >= 0.5; examples marked [borderline] have 0.3 <= J < 0.5 and are labelled unreliability by the primary rule, shown to fill the quota)"
        out += [head, ""]
        for _, r, lab in picks:
            n += 1
            cls_ = lab
            p, c, d = r.pmid, r.criterion, r.model
            vs = wide.loc[(p, c)]
            vline = "; ".join(f"{m}: {vs[m]}" for m in ORDER if isinstance(vs[m], str))
            maj = [m for m in ORDER if isinstance(vs[m], str) and vs[m] == r.plurality]

            def jj(m):
                a, b = ev[(p, c, d)]["cov"], ev[(p, c, m)]["cov"]
                return jac(a, b) if a and b else -1

            mb = max(maj, key=jj)
            l1 = "" if pd.isna(r.own_unanimous_l1) else f"; dissenter's repeated draws (RQ2 L1): {'unanimous' if r.own_unanimous_l1 == 1 else 'NOT unanimous'}"
            out += [f"### {n}. [{cls_}] PMID {p}, {c}: {d} says {r.verdict}, majority says {r.plurality} (pattern {r.pattern})", "",
                    f"- All verdicts: {vline}", f"- J = {r.jmax:.3f}{l1}"]
            for who, m in [("Dissenter", d), ("Majority model", mb)]:
                e = ev[(p, c, m)]
                out.append(f"- {who} ({m}) reason: {trunc(e['reason'], 330)}")
                out += [f"  - quote: \"{trunc(qt, 280)}\"" for qt in e["quotes"][:2]]
            out += ["- Rule correct? (y/n, note): ", ""]
    (OUT / "ambiguity_examples.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
