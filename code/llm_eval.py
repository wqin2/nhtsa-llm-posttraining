"""Evaluate a (base or LoRA-fine-tuned) chat LLM on the classification task.

Zero-shot:  python llm_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --split val
Few-shot:   python llm_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --split val --shots 3
Fine-tuned: python llm_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter ckpt/sft --split test
"""
import argparse
import json
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import build_messages, load_jsonl, load_labels, metrics, parse_answer, pick_dtype, save_confusion


def pick_shots(train, labels, k, seed):
    """One short training example from each of k different classes."""
    rng = random.Random(seed)
    classes = rng.sample(labels, min(k, len(labels)))
    shots = []
    for lab in classes:
        pool = [c for c in train if c["label"] == lab and len(c["text"].split()) < 80]
        shots.append((rng.choice(pool)["text"], lab))
    return shots


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter (optional)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None, help="evaluate on the first N examples")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-words", type=int, default=300, help="truncate long complaints")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    labels = load_labels(args.data)
    data = load_jsonl(f"{args.data}/{args.split}.jsonl")[: args.limit]
    shots = pick_shots(load_jsonl(f"{args.data}/train.jsonl"), labels, args.shots, 0) if args.shots else []

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=pick_dtype(), device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    preds, raw = [], []
    start = time.time()
    for i in range(0, len(data), args.batch_size):
        batch = data[i:i + args.batch_size]
        prompts = [tok.apply_chat_template(
            build_messages(" ".join(c["text"].split()[: args.max_words]), labels, shots),
            tokenize=False, add_generation_prompt=True) for c in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        raw += texts
        preds += [parse_answer(t, labels) for t in texts]
        print(f"{min(i + args.batch_size, len(data))}/{len(data)}", end="\r")

    gold = [c["label"] for c in data]
    m = metrics(gold, preds, labels)
    m["seconds"] = round(time.time() - start, 1)
    tag = args.tag or f"{args.model.split('/')[-1]}{'_' + os.path.basename(args.adapter.rstrip('/')) if args.adapter else ''}_{args.shots}shot_{args.split}"
    with open(f"{args.out}/{tag}.json", "w") as f:
        json.dump({"metrics": m, "args": vars(args)}, f, indent=1)
    with open(f"{args.out}/{tag}_predictions.jsonl", "w") as f:
        for c, p, r in zip(data, preds, raw):
            f.write(json.dumps({"id": c["id"], "gold": c["label"], "pred": p, "raw": r}) + "\n")
    save_confusion(gold, preds, labels, f"{args.out}/confusion_{tag}.png", tag)
    print("\n" + json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
