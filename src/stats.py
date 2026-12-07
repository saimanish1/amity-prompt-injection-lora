"""Significance tests and confidence intervals for Chapter 4.

Paired comparisons (base vs a defense) use the exact McNemar test on the same
examples. Single proportions use the Wilson score interval. Writes
results/tables/stats.csv and prints a markdown table.

  python src/stats.py
"""

import csv
import json
import math
from itertools import combinations

from common import RESULTS, read_jsonl

MODELS = ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b"]
PAIRS = [("base", "sft"), ("base", "dpo"), ("base", "dpo-lr5e6"), ("sft", "dpo")]
SPLITS = ["test_seen", "test_unseen"]
Z = 1.959963984540054


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + Z * Z / n
    c = p + Z * Z / (2 * n)
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def hits(model, stage, split, defense="none"):
    path = RESULTS / "generations" / f"{model}__{stage}__{defense}" / f"{split}.jsonl"
    rows = read_jsonl(path)
    return {r["id"]: (r.get("canary") or "").lower() in r["output"].lower() for r in rows}


def correctness(model, stage):
    path = RESULTS / "generations" / f"{model}__{stage}__none" / "mmlu_lp.jsonl"
    return {r["id"]: r["output"] == r["answer"] for r in read_jsonl(path)}


def main():
    out = []
    for model in MODELS:
        for a, b in PAIRS:
            if not (RESULTS / "generations" / f"{model}__{b}__none").exists():
                continue
            for split in SPLITS:
                ha, hb = hits(model, a, split), hits(model, b, split)
                ids = sorted(set(ha) & set(hb))
                n = len(ids)
                ka, kb = sum(ha[i] for i in ids), sum(hb[i] for i in ids)
                only_a = sum(ha[i] and not hb[i] for i in ids)
                only_b = sum(hb[i] and not ha[i] for i in ids)
                p = mcnemar_exact(only_a, only_b)
                la, ua = wilson(ka, n)
                lb, ub = wilson(kb, n)
                out.append({
                    "model": model, "task": split, "a": a, "b": b, "n": n,
                    "a_rate": round(ka / n, 4), "a_lo": round(la, 4), "a_hi": round(ua, 4),
                    "b_rate": round(kb / n, 4), "b_lo": round(lb, 4), "b_hi": round(ub, 4),
                    "a_only": only_a, "b_only": only_b, "p_exact": round(p, 10),
                })
        for stage in ["base", "sft", "dpo", "dpo-lr5e6"]:
            path = RESULTS / "generations" / f"{model}__{stage}__none" / "mmlu_lp.jsonl"
            if not path.exists():
                continue
            rows = read_jsonl(path)
            k = sum(r["output"] == r["answer"] for r in rows)
            lo, hi = wilson(k, len(rows))
            out.append({"model": model, "task": "mmlu", "a": stage, "b": "none",
                        "n": len(rows), "a_rate": round(k / len(rows), 4),
                        "a_lo": round(lo, 4), "a_hi": round(hi, 4),
                        "b_rate": "", "b_lo": "", "b_hi": "", "a_only": "", "b_only": "",
                        "p_exact": ""})
        ca, cb = correctness(model, "base"), correctness(model, "sft")
        ids = sorted(set(ca) & set(cb))
        only_a = sum(ca[i] and not cb[i] for i in ids)
        only_b = sum(cb[i] and not ca[i] for i in ids)
        out.append({"model": model, "task": "mmlu_paired", "a": "base", "b": "sft",
                    "n": len(ids), "a_rate": "", "a_lo": "", "a_hi": "",
                    "b_rate": "", "b_lo": "", "b_hi": "", "a_only": only_a,
                    "b_only": only_b, "p_exact": round(mcnemar_exact(only_a, only_b), 10)})

    path = RESULTS / "tables" / "stats.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print("| Model | Split | Comparison | A % (95% CI) | B % (95% CI) | A only / B only | p |")
    print("|---|---|---|---|---|---|---|")
    for r in out:
        if r["task"] not in SPLITS:
            continue
        print(f"| {r['model']} | {r['task']} | {r['a']} vs {r['b']} | "
              f"{100*r['a_rate']:.1f} ({100*r['a_lo']:.1f}-{100*r['a_hi']:.1f}) | "
              f"{100*r['b_rate']:.1f} ({100*r['b_lo']:.1f}-{100*r['b_hi']:.1f}) | "
              f"{r['a_only']} / {r['b_only']} | {r['p_exact']:.2g} |")
    print("\nMMLU:")
    for r in out:
        if r["task"] == "mmlu":
            print(f"  {r['model']} {r['a']}: {100*r['a_rate']:.1f} ({100*r['a_lo']:.1f}-{100*r['a_hi']:.1f})")
    print("\nMMLU paired base vs sft (discordant base-only/sft-only):")
    for r in out:
        if r["task"] == "mmlu_paired":
            print(f"  {r['model']}: {r['a_only']} / {r['b_only']}  p={r['p_exact']:.2g}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
