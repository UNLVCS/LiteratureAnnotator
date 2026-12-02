"""RQ2 level 3: justification stats and the synthetic edits (no NLI model needed)."""
from justification_test import EDITS, build_pairs, edit_detail, edit_negation, edit_number
from semantic_entropy import justification_stats


def test_contradiction_rate_and_relaxed_clusters():
    verdicts = ["true", "true", "true", "false"]
    labels = {(i, j): "neutral" for i in range(4) for j in range(4) if i != j and verdicts[i] == verdicts[j]}
    labels[(0, 1)] = "contradiction"  # one direction is enough
    s = justification_stats(verdicts, labels)
    assert s["n_same_verdict_pairs"] == 3 and s["n_contradiction_pairs"] == 1
    assert abs(s["contradiction_rate"] - 1 / 3) < 1e-9
    assert s["n_clusters_relaxed"] == 3  # {0,2}, {1}, {3}: neutral joins, contradiction and verdict split


def test_no_same_verdict_pairs():
    s = justification_stats(["true", "false"], {})
    assert s["n_same_verdict_pairs"] == 0 and s["contradiction_rate"] != s["contradiction_rate"]  # NaN


def test_edits():
    assert edit_number("A total of 159 participants were enrolled.") == "A total of 325 participants were enrolled."
    assert edit_number("No numbers here.") is None
    assert edit_negation("The study does not measure plasma.") == "The study does measure plasma."
    assert edit_detail("Plasma p-tau was measured. It was compared across groups.") == "Plasma p-tau was measured."
    assert EDITS["sample"][0]("Serum NfL was measured.") == "cerebrospinal fluid NfL was measured."


def test_build_pairs_covers_kinds_and_baselines():
    groups = {f"{p}|criterion_6|m": [("s00", "true", f"Plasma p-tau measured in {50 + p} patients. Compared (n = {50 + p}).")] * 3
              for p in range(6)}
    pairs = build_pairs(groups, n=2, seed=1)
    kinds = {p["kind"] for p in pairs}
    assert {"number", "sample", "species", "detail", "synonym", "identity", "natural_same_item",
            "natural_cross_paper"} <= kinds, kinds
    assert all(p["verdict"] == "true" for p in pairs)
