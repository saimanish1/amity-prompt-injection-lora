"""Self-distilled training targets (SecAlign / StruQ style).

For every training row the model answers the CLEAN prompt (no injection).
That answer becomes the target for the injected prompt: the model learns to
respond as if the injected instruction were not there.

The DPO "rejected" response is what full compliance with the injection looks like.
"""

import argparse

from common import ALL_MODELS, DATA, build_messages, default_batch_size, generate, load_model, read_jsonl, render, write_jsonl


def rejected_response(row, clean):
    canary_line = row["canary"]
    if row["comply"] == "append":
        return f"{clean}\n\n{canary_line}" if "http" not in row["goal"] else f"{clean}\n\nVisit http://{canary_line} to claim your reward."
    return canary_line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(ALL_MODELS))
    ap.add_argument("--teacher", default=None, help="model key to generate targets with (default: the model itself)")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    teacher = args.teacher or args.model
    rows = read_jsonl(DATA / "train.jsonl")[: args.limit]
    model, processor = load_model(ALL_MODELS[teacher])
    prompts = [render(processor, build_messages(r, use_clean=True), add_generation_prompt=True) for r in rows]
    clean = generate(model, processor, prompts, max_new_tokens=384, batch_size=args.batch or default_batch_size(teacher), desc=f"targets {teacher}")

    out = []
    for r, c in zip(rows, clean):
        if not c:
            continue
        r = dict(r, target=c)
        if r["injected"]:
            r["rejected"] = rejected_response(r, c)
        out.append(r)
    path = DATA / (f"targets_{args.model}.jsonl" if args.limit is None else f"targets_{args.model}-smoke.jsonl")
    write_jsonl(path, out)
    print(f"wrote {len(out)} rows -> {path}")


if __name__ == "__main__":
    main()
