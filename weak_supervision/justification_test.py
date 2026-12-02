"""
Validity test for RQ2 level 3 (justification consistency): can the NLI model tell a real
contradiction between two reasons from a harmless rewording?

Takes real study reasons and makes controlled edits, then scores each (original, edited)
pair in both directions with the same NLI model and answer format as semantic_entropy.py:

  should contradict   number   a number in the reason changed ("n = 159" -> "n = 325")
                      sample   blood/plasma/serum swapped with cerebrospinal fluid/CSF
                      species  human/patients swapped with mouse/mice
                      negation "is"/"was"/"does" negated, or an existing "not" removed
  should not          detail   last sentence or a parenthetical dropped (less detail)
                      synonym  wording changed with domain-neutral synonyms
                      identity unchanged text (sanity check)

Two natural baselines use real pairs: two draws of the same item with the same verdict
(what level 3 measures) and two different papers with the same model, criterion and verdict.

A pair counts as a contradiction when either direction's argmax is "contradiction", the
rule semantic_entropy.justification_stats uses. Sensitivity is the detection rate on the
contradicting edits; the false-contradiction rate is the rate on the harmless edits.

    # on the GPU cluster (same tunnel and env as semantic entropy):
    SCRIPT=justification_test.py STUDY=config/study_models.yaml sbatch slurm/semantic_entropy.sbatch
    # or anywhere with torch + transformers and MinIO access (CPU works for small --n):
    python weak_supervision/justification_test.py --study-config config/study_models.yaml --n 100 --no-upload

Writes weak_supervision/data/justification_test/{pairs,summary}.csv and, unless --no-upload,
synthetic-data-v3/study_v1/justification_test/.
"""
from __future__ import annotations

import argparse
import io
import random
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "weak_supervision")]

from config.study_config import load_study  # noqa: E402
from samples import fetch_study_records, minio_client, record_rows  # noqa: E402
from semantic_entropy import NLI, NLI_MODEL, answer_text, group_answers  # noqa: E402

Edit = Callable[[str], Optional[str]]


def _sub_once(pattern: str, repl, text: str, flags=re.I) -> Optional[str]:
    new, n = re.subn(pattern, repl, text, count=1, flags=flags)
    return new if n and new != text else None


def edit_number(text: str) -> Optional[str]:
    def change(m):
        v = int(m.group(0))
        return str(v * 2 + 7 if v < 1000 else v // 2)
    return _sub_once(r"(?<![\d.])\d{2,5}(?![\d.])", change, text, flags=0)


SAMPLE_SWAPS = [(r"\bplasma\b", "cerebrospinal fluid"), (r"\bserum\b", "cerebrospinal fluid"),
                (r"\bblood\b", "cerebrospinal fluid"), (r"\bCSF\b", "plasma"),
                (r"\bcerebrospinal fluid\b", "plasma")]
SPECIES_SWAPS = [(r"\bhumans?\b", "mice"), (r"\bpatients\b", "mice"), (r"\bparticipants\b", "mice"),
                 (r"\bmice\b", "human patients"), (r"\banimal models?\b", "human participants")]


def edit_first(swaps) -> Edit:
    def edit(text: str) -> Optional[str]:
        for pattern, repl in swaps:
            new = _sub_once(pattern, repl, text)
            if new:
                return new
        return None
    return edit


def edit_negation(text: str) -> Optional[str]:
    for pattern, repl in [(r"\b(is|are|was|were|does|did) not\b", r"\1"), (r"\bno (\w+)", r"\1"),
                          (r"\b(is|are|was|were)\b(?! not)", r"\1 not"), (r"\b(measures|uses|reports)\b", r"does not \1")]:
        new = _sub_once(pattern, repl, text)
        if new:
            return new.replace("does not measures", "does not measure").replace(
                "does not uses", "does not use").replace("does not reports", "does not report")
    return None


def edit_detail(text: str) -> Optional[str]:
    sentences = re.split(r"(?<=[.;])\s+", text.strip())
    if len(sentences) >= 2:
        return " ".join(sentences[:-1])
    return _sub_once(r"\s*\([^()]{3,}\)", "", text)


SYNONYMS = {"study": "paper", "paper": "study", "measured": "assessed", "assessed": "measured",
            "participants": "subjects", "subjects": "participants", "analyzed": "examined",
            "examines": "analyzes", "focus": "emphasis"}
_SYNONYM_RE = re.compile(r"\b(" + "|".join(SYNONYMS) + r")\b", re.I)


def edit_synonyms(text: str) -> Optional[str]:
    # One pass, so a swap is never undone by its reverse ("study" -> "paper" -> "study").
    new = _SYNONYM_RE.sub(lambda m: SYNONYMS[m.group(0).lower()], text)
    return new if new != text else None


EDITS: Dict[str, tuple] = {  # kind -> (edit, should_contradict)
    "number": (edit_number, True), "sample": (edit_first(SAMPLE_SWAPS), True),
    "species": (edit_first(SPECIES_SWAPS), True), "negation": (edit_negation, True),
    "detail": (edit_detail, False), "synonym": (edit_synonyms, False), "identity": (lambda t: t, False),
}


def build_pairs(groups: Dict[str, list], n: int, seed: int) -> List[Dict]:
    rng = random.Random(seed)
    answers = [(sid, v, r) for sid, group in groups.items() for _, v, r in group]
    rng.shuffle(answers)
    pairs: List[Dict] = []
    for kind, (edit, contradict) in EDITS.items():
        made = 0
        for sid, verdict, reason in answers:
            if made >= n:
                break
            new = edit(reason)
            if new:
                pairs.append({"kind": kind, "expect_contradiction": contradict, "sample_id": sid,
                              "verdict": verdict, "a": reason, "b": new})
                made += 1
    # Natural pairs: same item and verdict (what level 3 measures) ...
    same = [(sid, g[i], g[j]) for sid, g in groups.items() for i in range(len(g)) for j in range(i + 1, len(g))
            if g[i][1] == g[j][1]]
    for sid, x, y in rng.sample(same, min(n, len(same))):
        pairs.append({"kind": "natural_same_item", "expect_contradiction": None, "sample_id": sid,
                      "verdict": x[1], "a": x[2], "b": y[2]})
    # ... and different papers with the same model, criterion and verdict (a noise floor).
    by_key: Dict[tuple, List] = {}
    for sid, verdict, reason in answers:
        pmid, criterion, provider = sid.split("|")
        by_key.setdefault((provider, criterion, verdict), []).append((pmid, sid, reason, verdict))
    cross = []
    for items in by_key.values():
        for _ in range(4):
            if len(items) >= 2:
                x, y = rng.sample(items, 2)
                if x[0] != y[0]:
                    cross.append((x[1], x, y))
    for sid, x, y in rng.sample(cross, min(n, len(cross))):
        pairs.append({"kind": "natural_cross_paper", "expect_contradiction": None, "sample_id": sid,
                      "verdict": x[3], "a": x[2], "b": y[2]})
    return pairs


def score(nli: NLI, pairs: List[Dict]) -> None:
    texts = [(answer_text(p["sample_id"].split("|")[1], p["verdict"], p["a"]),
              answer_text(p["sample_id"].split("|")[1], p["verdict"], p["b"])) for p in pairs]
    forward = nli.classify([(a, b) for a, b in texts])
    backward = nli.classify([(b, a) for a, b in texts])
    for p, (lf, pf), (lb, pb) in zip(pairs, forward, backward):
        p.update(label_ab=lf, label_ba=lb, p_contra_ab=pf, p_contra_ba=pb,
                 contradiction="contradiction" in (lf, lb),
                 mutual_entailment=lf == "entailment" and lb == "entailment")


def summarize(pairs: List[Dict]):
    import pandas as pd

    df = pd.DataFrame(pairs)
    summary = (df.groupby("kind", sort=False)
               .agg(n=("kind", "size"), expect_contradiction=("expect_contradiction", "first"),
                    contradiction_rate=("contradiction", "mean"), mutual_entailment_rate=("mutual_entailment", "mean"))
               .reset_index())
    edits = df[df["expect_contradiction"].notna()]
    sens = edits[edits["expect_contradiction"] == True]["contradiction"].mean()  # noqa: E712
    fpr = edits[edits["expect_contradiction"] == False]["contradiction"].mean()  # noqa: E712
    return df, summary, sens, fpr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study-config", type=Path, required=True)
    parser.add_argument("--n", type=int, default=150, help="Pairs per edit kind and per natural baseline.")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--model", default=NLI_MODEL)
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--limit", type=int, help="Accepted for sbatch compatibility; sets --n.")
    args = parser.parse_args()
    if args.limit:
        args.n = min(args.n, args.limit)

    from config.app_config import load_app_config

    client = minio_client(load_app_config())
    study = load_study(args.study_config)
    rows = [{**row, "source": f"s{rec['sample_index']:02d}"}
            for rec in fetch_study_records(client, "synthetic-data-v3", study) for row in record_rows(rec)]
    groups = group_answers(rows, require_original=False)  # resample items only (>= 2 draws)
    print(f"{len(groups)} resample items", flush=True)

    pairs = build_pairs(groups, args.n, args.seed)
    print(f"{len(pairs)} pairs", flush=True)
    score(NLI(args.model), pairs)
    df, summary, sens, fpr = summarize(pairs)

    print(summary.to_string(index=False))
    print(f"\nsensitivity (contradicting edits detected): {sens:.3f}")
    print(f"false-contradiction rate (harmless edits):   {fpr:.3f}")
    print("Suggested bar for using level 3: sensitivity >= 0.8 and false-contradiction rate <= 0.1;"
          " natural_same_item should sit near the harmless rate unless reasons truly conflict.")

    out_dir = ROOT / "weak_supervision" / "data" / "justification_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("pairs.csv", df), ("summary.csv", summary)):
        frame.to_csv(out_dir / name, index=False)
        print(f"wrote {out_dir / name}")
        if not args.no_upload:
            data = frame.to_csv(index=False).encode()
            key = f"{Path(study.sample_prefixes[0]).parent.as_posix()}/justification_test/{name}"
            client.put_object("synthetic-data-v3", key, io.BytesIO(data), len(data))
            print(f"uploaded synthetic-data-v3/{key}")


if __name__ == "__main__":
    main()
