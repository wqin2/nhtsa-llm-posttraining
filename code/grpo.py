"""GRPO (group relative policy optimization) on top of the LoRA SFT model.

Policy:    SFT model (base + SFT adapter, merged) + a NEW trainable LoRA adapter.
Reference: the same merged SFT model with the new adapter switched off, so the KL penalty keeps
           the policy close to the SFT model it started from.
Reward:    1 if the parsed answer is the correct system, 0 if it is another system,
           -0.5 if the answer cannot be parsed. Verifiable: no reward model.

For each step:
  1. sample a batch of training complaints; for each, sample G answers at temperature 1
  2. reward every answer; advantage A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
  3. drop groups whose G rewards are all equal (A = 0, no learning signal); log how many
  4. one gradient step (strictly on-policy, so the PPO ratio is 1 and no clipping is needed) on
        loss = mean_i [ -A_i * mean_t log pi(o_it) + beta * mean_t KL_t(pi || pi_ref) ]
     with the k3 KL estimator  KL_t = exp(r_t) - r_t - 1,  r_t = log pi_ref - log pi.

Outputs (--out): merged_sft/ (the reference model, also the base for evaluation),
                 grpo_adapter/, train_log.json
Evaluate with:   python code/llm_eval.py --model <out>/merged_sft --adapter <out>/grpo_adapter ...
"""
import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_constant_schedule_with_warmup

from common import build_messages, load_jsonl, load_labels, parse_answer, pick_dtype


def reward(text, gold, labels):
    pred = parse_answer(text, labels)
    if pred is None:
        return -0.5
    return 1.0 if pred == gold else 0.0


def completion_mask(comp, stop_ids):
    """1 for completion tokens up to and including the first stop token, 0 after it."""
    is_stop = torch.zeros_like(comp, dtype=torch.bool)
    for s in stop_ids:
        is_stop |= comp == s
    seen = torch.cumsum(is_stop.int(), dim=1)
    return ((seen == 0) | (is_stop & (seen == 1))).long()


def token_logprobs(model, seqs, attn, n_comp):
    """Log-probabilities of the last n_comp tokens of each sequence (left-padded prompts)."""
    pos = (attn.cumsum(dim=1) - 1).clamp(min=0)
    out = model(input_ids=seqs, attention_mask=attn, position_ids=pos, logits_to_keep=n_comp + 1)
    logits = out.logits[:, :-1].float()                        # positions predicting the completion
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(-1, seqs[:, -n_comp:].unsqueeze(-1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--sft-adapter", required=True)
    ap.add_argument("--data", default="data_v3")
    ap.add_argument("--out", default="ckpt/grpo")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=64, help="complaints sampled per step")
    ap.add_argument("--group-size", type=int, default=8, help="answers sampled per complaint (G)")
    ap.add_argument("--max-groups", type=int, default=16, help="mixed groups trained on per step")
    ap.add_argument("--gen-chunk", type=int, default=16, help="complaints per generate() call")
    ap.add_argument("--micro-batch", type=int, default=16, help="sequences per forward/backward")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty weight")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-words", type=int, default=300)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    labels = load_labels(args.data)
    train = load_jsonl(f"{args.data}/train.jsonl")
    random.shuffle(train)

    # 1. Reference = SFT model, merged into the base weights and saved (also used for evaluation).
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    dtype = pick_dtype(training=True)
    merged_dir = f"{args.out}/merged_sft"
    if not os.path.exists(f"{merged_dir}/config.json"):
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
        base = PeftModel.from_pretrained(base, args.sft_adapter).merge_and_unload()
        base.save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        del base
    model = AutoModelForCausalLM.from_pretrained(merged_dir, torch_dtype=dtype, device_map="auto")
    model.config.use_cache = True
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # 2. Policy = reference + new LoRA adapter (disable_adapter() gives back the reference).
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_constant_schedule_with_warmup(opt, num_warmup_steps=10)
    stop_ids = {tok.eos_token_id}
    if tok.pad_token_id is not None:
        stop_ids.add(tok.pad_token_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    log, cursor, start = [], 0, time.time()
    for step in range(1, args.steps + 1):
        batch = train[cursor: cursor + args.prompts_per_step]
        cursor = (cursor + args.prompts_per_step) % (len(train) - args.prompts_per_step)

        # --- rollouts (no gradient) ---
        model.eval()
        model.gradient_checkpointing_disable()
        groups = []          # (seqs, attn, comp_mask, rewards) per complaint
        all_rewards = []
        prompts = [tok.apply_chat_template(
            build_messages(" ".join(c["text"].split()[: args.max_words]), labels),
            tokenize=False, add_generation_prompt=True) for c in batch]
        enc_all = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        p_len, T = enc_all["input_ids"].shape[1], args.max_new_tokens
        with torch.no_grad():
            for i in range(0, len(batch), args.gen_chunk):   # one padding for the whole step, so all
                chunk = batch[i: i + args.gen_chunk]          # sequences share prompt and answer lengths
                ids = enc_all["input_ids"][i: i + args.gen_chunk]
                am = enc_all["attention_mask"][i: i + args.gen_chunk]
                out = model.generate(input_ids=ids, attention_mask=am, do_sample=True,
                                     temperature=args.temperature, top_p=1.0, top_k=0,
                                     num_return_sequences=args.group_size, max_new_tokens=T,
                                     pad_token_id=pad_id, use_cache=True)
                comp = out[:, p_len:]
                if comp.shape[1] < T:                          # all answers stopped early: pad to T
                    comp = torch.nn.functional.pad(comp, (0, T - comp.shape[1]), value=pad_id)
                cmask = completion_mask(comp, stop_ids)
                pids = ids.repeat_interleave(args.group_size, dim=0)
                pmask = am.repeat_interleave(args.group_size, dim=0)
                texts = tok.batch_decode(comp * cmask + pad_id * (1 - cmask), skip_special_tokens=True)
                for j, c in enumerate(chunk):
                    sl = slice(j * args.group_size, (j + 1) * args.group_size)
                    r = torch.tensor([reward(t, c["label"], labels) for t in texts[sl]])
                    all_rewards.append(r)
                    groups.append((torch.cat([pids[sl], comp[sl]], dim=1),
                                   torch.cat([pmask[sl], cmask[sl]], dim=1), cmask[sl], r))

        rewards = torch.stack(all_rewards)                                    # (prompts, G)
        mixed = [g for g in groups if g[3].std() > 0]
        entry = {"step": step, "mean_reward": rewards.mean().item(),
                 "accuracy": (rewards == 1).float().mean().item(),
                 "parse_fail": (rewards < 0).float().mean().item(),
                 "mixed_group_share": len(mixed) / len(groups)}
        mixed = mixed[: args.max_groups]

        # --- one policy-gradient step on the mixed groups ---
        if mixed:
            model.train()
            model.gradient_checkpointing_enable()
            seqs = torch.cat([g[0] for g in mixed])
            attn = torch.cat([g[1] for g in mixed])
            cm = torch.cat([g[2] for g in mixed]).float()
            adv = torch.cat([(g[3] - g[3].mean()) / (g[3].std() + 1e-4) for g in mixed]).to(device)
            n_comp, n_seq = cm.shape[1], seqs.shape[0]
            pg_sum = kl_sum = 0.0
            for k in range(0, n_seq, args.micro_batch):
                s, a, m, A = (seqs[k:k + args.micro_batch], attn[k:k + args.micro_batch],
                              cm[k:k + args.micro_batch].to(device), adv[k:k + args.micro_batch])
                with torch.no_grad(), model.disable_adapter():
                    ref_lp = token_logprobs(model, s, a, n_comp)
                lp = token_logprobs(model, s, a, n_comp)
                diff = ref_lp - lp
                kl = torch.exp(diff) - diff - 1
                n_tok = m.sum(dim=1).clamp(min=1)
                pg = -(A * (lp * m).sum(dim=1) / n_tok)
                kl_seq = (kl * m).sum(dim=1) / n_tok
                loss = (pg + args.beta * kl_seq).sum() / n_seq
                loss.backward()
                pg_sum += pg.sum().item()
                kl_sum += kl_seq.sum().item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            entry.update({"pg_loss": pg_sum / n_seq, "kl": kl_sum / n_seq, "trained_groups": len(mixed)})
        entry["elapsed_s"] = round(time.time() - start, 1)
        log.append(entry)
        if step % 10 == 0 or step == 1:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry.items()}, flush=True)

    model.save_pretrained(f"{args.out}/grpo_adapter")
    with open(f"{args.out}/train_log.json", "w") as f:
        json.dump({"args": vars(args), "log": log}, f, indent=1)
    print(f"done: {args.steps} steps in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
