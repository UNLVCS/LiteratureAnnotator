"""
Semantic entropy over reason texts (HANDOFF §5a level (b), Farquhar et al. 2024). Runs on the GPU
cluster via slurm/semantic_entropy.sbatch; needs torch + transformers, so not on vostok.

For each (pmid, criterion, provider) the original answer and its resamples
(entropy/s01..s05) are clustered greedily by bidirectional entailment: an answer joins a
cluster if it has the same verdict as the cluster's first member and the NLI model says
each entails the other. Discrete semantic entropy is the Shannon entropy (nats) of the
cluster sizes. The table goes to MinIO as OUTPUT_OBJECT; entropy.load_semantic_entropy
reads it on vostok.

Columns: sample_id, n (answers, original included), n_clusters, semantic_entropy,
orig_in_largest (the original's cluster is a largest one), largest_share,
n_truncated (answers longer than the NLI model's input).
"""

from __future__ import annotations

import argparse
import io
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "weak_supervision")]

from entropy import PREFIXES  # noqa: E402
from config.study_config import load_study
from samples import fetch_records, fetch_study_records, minio_client, record_rows  # noqa: E402

NLI_MODEL = "microsoft/deberta-v2-xlarge-mnli"  # the model Farquhar et al. used
OUTPUT_OBJECT = "entropy/semantic_entropy.parquet"
MAX_LEN = 512

Answer = Tuple[str, str]  # (verdict, reason)


def answer_text(criterion: str, verdict: str, reason: str) -> str:
    # The verdict is in the text so "blood is not a biomarker" under true and under false
    # never read as the same claim.
    return f"{criterion.replace('_', ' ').capitalize()}. Answer: {verdict}. Reason: {reason}"


def cluster(verdicts: Sequence[str], entails: Callable[[int, int], bool]) -> List[int]:
    """Greedy bidirectional-entailment clustering; returns a cluster id per answer.

    Each answer is compared with the first member of each existing cluster, in order.
    """
    reps: List[int] = []
    ids: List[int] = []
    for i, v in enumerate(verdicts):
        for c, r in enumerate(reps):
            if verdicts[r] == v and entails(i, r) and entails(r, i):
                ids.append(c)
                break
        else:
            reps.append(i)
            ids.append(len(reps) - 1)
    return ids


def summarize(ids: List[int]) -> Dict:
    """Entropy stats from cluster ids; ids[0] is the original answer."""
    sizes = Counter(ids)
    n = len(ids)
    largest = max(sizes.values())
    return {
        "n": n,
        "n_clusters": len(sizes),
        "semantic_entropy": -sum(s / n * math.log(s / n) for s in sizes.values()),
        "orig_in_largest": sizes[ids[0]] == largest,
        "largest_share": largest / n,
    }


class NLI:
    def __init__(self, model_name: str = NLI_MODEL, batch_size: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entail_id = labels["entailment"]
        self.id2label = {k: v.lower() for k, v in self.model.config.id2label.items()}
        self.batch_size = batch_size

    def classify(self, pairs: List[Tuple[str, str]]) -> List[Tuple[str, float]]:
        """(argmax label, P(contradiction)) for each (premise, hypothesis)."""
        contra_id = {v: k for k, v in self.id2label.items()}["contradiction"]
        out: List[Tuple[str, float]] = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i:i + self.batch_size]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], truncation=True,
                           max_length=MAX_LEN, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                probs = self.model(**enc).logits.float().softmax(-1)
            out += [(self.id2label[int(p.argmax())], float(p[contra_id])) for p in probs]
        return out

    def entailment(self, pairs: List[Tuple[str, str]]) -> List[bool]:
        """Argmax == entailment for each (premise, hypothesis)."""
        return [label == "entailment" for label, _ in self.classify(pairs)]

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text)["input_ids"])


def group_answers(rows: List[Dict], require_original: bool = True) -> Dict[str, List[Tuple[str, str, str]]]:
    """sample_id -> [(source, verdict, reason)], original first; unparsed answers dropped."""
    groups: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    for r in rows:
        if r["verdict"] is None or not r["reason"]:
            continue
        sid = f"{r['pmid']}|{r['criterion']}|{r['provider']}"
        groups[sid].append((r["source"], r["verdict"], r["reason"]))
    for answers in groups.values():
        answers.sort(key=lambda a: (a[0] != "original", a[0]))
    return {sid: a for sid, a in groups.items() if len(a) >= 2 and (not require_original or a[0][0] == "original")}


def justification_stats(verdicts: Sequence[str], labels: Dict[Tuple[int, int], str]) -> Dict:
    """RQ2 level 3 from ordered-pair NLI labels of same-verdict answers.

    A same-verdict pair contradicts when either direction is labeled contradiction. The
    relaxed clustering joins same-verdict answers that do not contradict each other, so
    added or omitted detail (neutral) no longer splits clusters as strict entailment does.
    """
    n = len(verdicts)
    unordered = [(i, j) for i in range(n) for j in range(i + 1, n) if verdicts[i] == verdicts[j]]
    contra = sum("contradiction" in (labels[(i, j)], labels[(j, i)]) for i, j in unordered)
    relaxed = summarize(cluster(verdicts, lambda i, j: labels[(i, j)] != "contradiction"))
    return {
        "n_same_verdict_pairs": len(unordered),
        "n_contradiction_pairs": contra,
        "contradiction_rate": contra / len(unordered) if unordered else float("nan"),
        "n_clusters_relaxed": relaxed["n_clusters"],
        "semantic_entropy_relaxed": relaxed["semantic_entropy"],
    }


def run(nli: NLI, groups: Dict[str, List[Tuple[str, str, str]]], log_every: int = 1000,
        has_original: bool = True, pair_rows: List[Dict] | None = None):
    import pandas as pd

    out = []
    for k, (sid, answers) in enumerate(groups.items(), 1):
        criterion = sid.split("|")[1]
        texts = [answer_text(criterion, v, r) for _, v, r in answers]
        verdicts = [v for _, v, _ in answers]
        # All same-verdict ordered pairs in one batch; the greedy passes then read the cache.
        pairs = [(i, j) for i in range(len(texts)) for j in range(len(texts)) if i != j and verdicts[i] == verdicts[j]]
        scored = dict(zip(pairs, nli.classify([(texts[i], texts[j]) for i, j in pairs]))) if pairs else {}
        labels = {p: label for p, (label, _) in scored.items()}
        ids = cluster(verdicts, lambda i, j: labels[(i, j)] == "entailment")
        stats = summarize(ids)
        if not has_original:
            del stats["orig_in_largest"]
        stats["n_truncated"] = sum(nli.n_tokens(t) > MAX_LEN // 2 for t in texts)  # a pair holds two answers
        stats.update(justification_stats(verdicts, labels))
        out.append({"sample_id": sid, **stats})
        if pair_rows is not None:
            for (i, j), (label, p_contra) in scored.items():
                pair_rows.append({"sample_id": sid, "source_i": answers[i][0], "source_j": answers[j][0],
                                  "verdict": verdicts[i], "label": label, "p_contradiction": p_contra,
                                  "premise": answers[i][2], "hypothesis": answers[j][2]})
        if k % log_every == 0:
            print(f"{k}/{len(groups)} samples", flush=True)
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=NLI_MODEL)
    parser.add_argument("--limit", type=int, help="Only the first N samples (smoke test).")
    parser.add_argument("--no-upload", action="store_true", help="Write locally only.")
    parser.add_argument("--study-config", type=Path)
    args = parser.parse_args()

    from config.app_config import load_app_config

    app_config = load_app_config()
    client = minio_client(app_config)
    study = load_study(args.study_config) if args.study_config else None
    bucket = "synthetic-data-v3" if study else app_config.minio.synthetic_data_bucket
    rows = []
    if study:
        for record in fetch_study_records(client, bucket, study):
            rows.extend({**row, "source": f"s{record['sample_index']:02d}"} for row in record_rows(record))
    else:
        for source, prefix in [("original", ""), *[(p.split("/")[-1], p) for p in PREFIXES]]:
            records = fetch_records(client, bucket, prefix=prefix)
            print(f"{source}: {len(records)} records", flush=True)
            rows += [{**r, "source": source} for rec in records for r in record_rows(rec)]
    groups = group_answers(rows, require_original=study is None)
    print(f"{len(groups)} groups with at least two answers", flush=True)
    if args.limit:
        groups = dict(list(groups.items())[: args.limit])
        print(f"limited to the first {len(groups)} groups", flush=True)

    import pandas as pd

    pair_rows: List[Dict] = []
    table = (run(NLI(args.model), groups, has_original=study is None, pair_rows=pair_rows) if groups
             else run(None, {}))
    outputs = {"study_semantic_entropy.parquet" if study else "semantic_entropy.parquet": table}
    if study:  # pair-level NLI labels and texts, for auditing levels 3 (justification) by hand
        outputs["study_nli_pairs.parquet"] = pd.DataFrame(pair_rows)
    if not table.empty:
        print(table.describe().to_string())
    for filename, frame in outputs.items():
        local = ROOT / "weak_supervision" / "data" / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(local, index=False)
        print(f"wrote {local} ({len(frame)} rows)")
        if not args.no_upload:
            data = io.BytesIO()
            frame.to_parquet(data, index=False)
            name = f"{Path(study.sample_prefixes[0]).parent.as_posix()}/{filename}" if study else OUTPUT_OBJECT
            client.put_object(bucket, name, io.BytesIO(data.getvalue()), len(data.getvalue()))
            print(f"uploaded {bucket}/{name}")


if __name__ == "__main__":
    main()
