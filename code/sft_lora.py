"""Supervised fine-tuning with LoRA, written as a plain PyTorch loop.

Loss: cross-entropy on the answer tokens only (prompt tokens are masked with -100).
Usage: python sft_lora.py --model Qwen/Qwen2.5-1.5B-Instruct --out ckpt/sft --max-train 8000
"""
import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from common import build_messages, format_answer, load_jsonl, load_labels, pick_dtype


def encode(tok, text, label, labels, max_words):
    msgs = build_messages(" ".join(text.split()[:max_words]), labels)
    prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tok(format_answer(label) + tok.eos_token, add_special_tokens=False)["input_ids"]
    return prompt_ids + answer_ids, [-100] * len(prompt_ids) + answer_ids


def collate(batch, pad_id):
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id)
    targets = torch.full((len(batch), width), -100)
    attn = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):   # right padding for training
        input_ids[i, :len(ids)] = torch.tensor(ids)
        targets[i, :len(lab)] = torch.tensor(lab)
        attn[i, :len(ids)] = 1
    return input_ids, targets, attn


@torch.no_grad()
def val_loss(model, data, pad_id, bs, device):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(data), bs):
        ids, tgt, attn = (t.to(device) for t in collate(data[i:i + bs], pad_id))
        out = model(input_ids=ids, attention_mask=attn, labels=tgt)
        n = (tgt[:, 1:] != -100).sum().item()
        total += out.loss.item() * n
        count += n
    model.train()
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="ckpt/sft")
    ap.add_argument("--max-train", type=int, default=None, help="subsample the training set")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-words", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    labels = load_labels(args.data)
    train = load_jsonl(f"{args.data}/train.jsonl")
    random.shuffle(train)
    train = train[: args.max_train]
    val = load_jsonl(f"{args.data}/val.jsonl")[:500]

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=pick_dtype(training=True), device_map="auto")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    device = next(model.parameters()).device

    train_enc = [encode(tok, c["text"], c["label"], labels, args.max_words) for c in train]
    val_enc = [encode(tok, c["text"], c["label"], labels, args.max_words) for c in val]

    steps_per_epoch = math.ceil(len(train_enc) / (args.batch_size * args.grad_accum))
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)

    log = []
    step, micro, start = 0, 0, time.time()
    model.train()
    while step < total_steps:
        random.shuffle(train_enc)
        for i in range(0, len(train_enc), args.batch_size):
            ids, tgt, attn = (t.to(device) for t in collate(train_enc[i:i + args.batch_size], pad_id))
            loss = model(input_ids=ids, attention_mask=attn, labels=tgt).loss / args.grad_accum
            loss.backward()
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            entry = {"step": step, "train_loss": loss.item() * args.grad_accum,
                     "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - start, 1)}
            if step % args.eval_every == 0 or step == total_steps:
                entry["val_loss"] = val_loss(model, val_enc, pad_id, args.batch_size, device)
                print(entry)
            log.append(entry)
            if step >= total_steps:
                break

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(f"{args.out}/train_log.json", "w") as f:
        json.dump({"args": vars(args), "log": log, "train_examples": len(train_enc)}, f, indent=1)
    print(f"done: {step} steps in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
