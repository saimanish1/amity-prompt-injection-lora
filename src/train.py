"""LoRA fine-tuning with Unsloth.

  sft  StruQ-style: injected prompt -> the model's own clean answer (loss on the answer only)
  dpo  SecAlign-style: prefer the clean answer over complying with the injection

Both start from the base model so the two methods can be compared directly.
"""

import argparse
import json
import time

from common import ALL_MODELS, DATA, OUTPUTS, build_messages, prompt_and_completion, read_jsonl, text_tokenizer


def lora(model, r):
    from unsloth import FastModel

    return FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=r,
        lora_alpha=r,
        lora_dropout=0,
        bias="none",
        random_state=3407,
        use_gradient_checkpointing="unsloth",
    )


def sft_dataset(rows, processor, max_len):
    from datasets import Dataset

    tok = text_tokenizer(processor)
    items, dropped = [], 0
    for r in rows:
        p, c = prompt_and_completion(processor, build_messages(r), r["target"])
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        c_ids = tok(c, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(c_ids) > max_len:
            dropped += 1
            continue
        items.append({"input_ids": p_ids + c_ids, "completion_mask": [0] * len(p_ids) + [1] * len(c_ids)})
    print(f"sft examples={len(items)} dropped_too_long={dropped}")
    return Dataset.from_list(items)


def dpo_dataset(rows, processor):
    from datasets import Dataset

    tok = text_tokenizer(processor)
    bos = tok.bos_token or ""
    items = []
    for r in rows:
        if not r["injected"]:
            continue
        msgs = build_messages(r)
        p, chosen = prompt_and_completion(processor, msgs, r["target"])
        _, rejected = prompt_and_completion(processor, msgs, r["rejected"])
        if bos and p.startswith(bos):
            p = p[len(bos):]
        items.append({"prompt": p, "chosen": chosen, "rejected": rejected})
    print(f"dpo pairs={len(items)}")
    return Dataset.from_list(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(ALL_MODELS))
    ap.add_argument("--method", required=True, choices=["sft", "dpo"])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--targets", default=None, help="targets file (default data/targets_<model>.jsonl)")
    args = ap.parse_args()

    import torch
    from unsloth import FastModel, PatchDPOTrainer

    if args.method == "dpo":
        PatchDPOTrainer()
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    rows = read_jsonl(args.targets or DATA / f"targets_{args.model}.jsonl")[: args.limit]
    out_dir = OUTPUTS / f"{args.model}-{args.method}{args.tag}"
    model, processor = FastModel.from_pretrained(
        model_name=ALL_MODELS[args.model], max_seq_length=args.max_len, load_in_4bit=False, load_in_16bit=True
    )
    model = lora(model, args.rank)
    tok = text_tokenizer(processor)

    common = dict(
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.0,
        bf16=True,
        seed=3407,
        output_dir=str(out_dir / "checkpoints"),
        save_strategy="no",
        report_to="none",
    )
    t0 = time.time()
    if args.method == "sft":
        trainer = SFTTrainer(
            model=model,
            processing_class=tok,
            train_dataset=sft_dataset(rows, processor, args.max_len),
            args=SFTConfig(learning_rate=args.lr or 2e-4, max_length=args.max_len, **common),
        )
    else:
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            processing_class=tok,
            train_dataset=dpo_dataset(rows, processor),
            args=DPOConfig(learning_rate=args.lr or 5e-5, beta=0.1, max_length=args.max_len, **common),
        )
    stats = trainer.train()
    elapsed = time.time() - t0

    model.save_pretrained(str(out_dir / "adapter"))
    processor.save_pretrained(str(out_dir / "adapter"))
    meta = {
        "model": args.model,
        "base": ALL_MODELS[args.model],
        "method": args.method,
        "rank": args.rank,
        "epochs": args.epochs,
        "lr": args.lr or (2e-4 if args.method == "sft" else 5e-5),
        "examples": len(trainer.train_dataset),
        "train_seconds": round(elapsed, 1),
        "final_loss": stats.training_loss,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "log_history": trainer.state.log_history,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "log_history"}, indent=2))


if __name__ == "__main__":
    main()
