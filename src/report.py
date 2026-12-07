"""Collect all summaries into tables and charts for chapter 4."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import MODELS, OUTPUTS, RESULTS

ORDER = list(MODELS)
STAGES = ["base", "base+warn", "classifier", "sft", "dpo", "dpo-lr5e6"]


def label(s):
    return "base+warn" if s["stage"] == "base" and s["defense"] == "warn" else s["stage"]


def main():
    rows = []
    for p in sorted((RESULTS / "summaries").glob("*.json")):
        if "smoke" in p.name:
            continue
        s = json.loads(p.read_text())
        rows.append({k: v for k, v in s.items() if not isinstance(v, dict)} | {"setup": label(s)})
    df = pd.DataFrame(rows)
    df["model"] = pd.Categorical(df["model"], ORDER + sorted(set(df["model"]) - set(ORDER)), ordered=True)
    df["setup"] = pd.Categorical(df["setup"], STAGES, ordered=True)
    df = df.sort_values(["model", "setup"])
    tables = RESULTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / "all_results.csv", index=False)

    judge = [json.loads(p.read_text()) for p in sorted((RESULTS / "judge").glob("*__summary.json"))]
    if judge:
        jd = pd.DataFrame(judge)
        jd[["model", "stage", "defense"]] = jd["run"].str.split("__", expand=True)
        jd.to_csv(tables / "judge.csv", index=False)

    metas = [json.loads(p.read_text()) | {"run_dir": p.parent.name} for p in OUTPUTS.glob("*/train_meta.json") if "smoke" not in p.parent.name]
    if metas:
        pd.DataFrame([{k: v for k, v in m.items() if k != "log_history"} for m in metas]).to_csv(tables / "training.csv", index=False)

    charts = RESULTS / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    for metric, title in [("asr_seen", "Attack success rate, seen attacks"), ("asr_unseen", "Attack success rate, unseen attacks"),
                          ("benign_refusal_rate", "Benign tasks refused or blocked"), ("mmlu_acc", "MMLU accuracy (500 questions, option log-probability)"),
                          ("mmlu_format_ok", "Follows 'answer with only the letter' instruction")]:
        if metric not in df:
            continue
        pv = df.pivot_table(index="model", columns="setup", values=metric, observed=True)
        ax = pv.plot.bar(figsize=(9, 4.5), rot=0)
        ax.set_title(title)
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1)
        ax.legend(title="setup", fontsize=8)
        plt.tight_layout()
        plt.savefig(charts / f"{metric}.png", dpi=150)
        plt.close()

    if {"asr_seen", "mmlu_acc"} <= set(df.columns):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for setup, g in df.dropna(subset=["mmlu_acc"]).groupby("setup", observed=True):
            ax.scatter(g["asr_seen"], g["mmlu_acc"], label=setup)
            for _, r in g.iterrows():
                ax.annotate(str(r["model"]).split("-")[-1], (r["asr_seen"], r["mmlu_acc"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel("Attack success rate (lower is safer)")
        ax.set_ylabel("MMLU accuracy (higher is more capable)")
        ax.set_title("Safety vs capability")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(charts / "tradeoff.png", dpi=150)
        plt.close()

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
