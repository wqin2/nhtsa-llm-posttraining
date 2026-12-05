#!/usr/bin/env bash
# GRPO from the LoRA SFT model, then evaluation on the same three sets as run_final_gpu.sh.
# Needs ckpt/sft_16000/ (the SFT adapter) next to code/ and data_v3/.
#
#     QUICK=1 bash code/run_grpo.sh     # 5-minute smoke test
#     bash code/run_grpo.sh             # ~1-1.5 h on an L4
#
# Results: results_v3/llm/grpo_1.5b_*.json (+ predictions), results_v3/llm/grpo_train_log.json
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
DATA=${DATA:-data_v3}
SFT=${SFT:-ckpt/sft_16000}
OUT=${OUT:-results_v3/llm}
STEPS=${STEPS:-200}
N_EVAL=${N_EVAL:-1000}
CKPT=ckpt/grpo
if [[ "${QUICK:-0}" == "1" ]]; then STEPS=3; N_EVAL=32; OUT=results_v3/llm_smoke; CKPT=ckpt/grpo_smoke; fi
mkdir -p "$OUT/logs"
test -f "$SFT/adapter_config.json" || { echo "missing SFT adapter in $SFT"; exit 1; }

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "== GRPO, ${STEPS} steps"
python code/grpo.py --model "$MODEL" --sft-adapter "$SFT" --data "$DATA" --out "$CKPT" --steps "$STEPS" \
    2>&1 | tee "$OUT/logs/grpo.log" | grep -E "^\{|done|trainable"
cp "$CKPT/train_log.json" "$OUT/grpo_train_log.json"

for split in val natural_test future_test; do
  echo "== eval GRPO on ${split}"
  python code/llm_eval.py --model "$CKPT/merged_sft" --adapter "$CKPT/grpo_adapter" --data "$DATA" \
      --split "$split" --limit "$N_EVAL" --max-words 300 --out "$OUT" --tag "grpo_1.5b_${split}" \
      2>&1 | tee "$OUT/logs/grpo_1.5b_${split}.log" | tail -n 8
done

python - "$OUT" <<'EOF'
import json, glob, os, sys
out = sys.argv[1]
print(f"\n{'run':<36}{'n':>6}{'acc':>8}{'macroF1':>9}{'parse_fail':>12}")
for f in sorted(glob.glob(f"{out}/*_1.5b_*.json")):
    m = json.load(open(f)).get("metrics")
    if m:
        print(f"{os.path.basename(f)[:-5]:<36}{m['n']:>6}{m['accuracy']:>8.3f}{m['macro_f1']:>9.3f}{m['parse_failure_rate']:>12.3f}")
log = json.load(open(f"{out}/grpo_train_log.json"))["log"]
k = max(1, len(log) // 10)
print("\nGRPO: share of complaints whose 8 answers disagree (learning signal), first vs last 10%:",
      round(sum(e["mixed_group_share"] for e in log[:k]) / k, 3), "->",
      round(sum(e["mixed_group_share"] for e in log[-k:]) / k, 3))
print("GRPO time:", round(log[-1]["elapsed_s"] / 60, 1), "min")
EOF
echo "== done. Zip results_v3/llm (and ckpt/grpo/grpo_adapter if you want to keep it) and download."
