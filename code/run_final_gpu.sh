#!/usr/bin/env bash
# Final-report GPU runs on data_v3: zero-shot Qwen2.5-1.5B, LoRA SFT, and the SFT model,
# each scored on validation, natural_test and future_test (1,000 complaints each).
#
# Run from the cs230 folder on the GPU machine, inside tmux:
#     bash code/run_final_gpu.sh            # full run (~1-1.5 h on an L4 / A10G)
#     QUICK=1 bash code/run_final_gpu.sh    # 5-minute smoke test of every step
#     On a Colab T4 (no bf16, 15 GB):
#     N_TRAIN=4000 SFT_BS=2 SFT_ACCUM=8 MAX_WORDS=200 bash code/run_final_gpu.sh
#
# Results: results_v3/llm/*.json (+ predictions and confusion matrices), ckpt/, logs in results_v3/llm/logs/
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
DATA=${DATA:-data_v3}
OUT=${OUT:-results_v3/llm}
N_EVAL=${N_EVAL:-1000}       # complaints per evaluation set
N_TRAIN=${N_TRAIN:-16000}    # SFT training complaints (1,000 optimizer steps at batch 8 x 2)
MAX_WORDS=${MAX_WORDS:-300} # same truncation for training and evaluation
SFT_BS=${SFT_BS:-8}          # micro-batch; on a T4 use SFT_BS=2 SFT_ACCUM=8 (same effective batch 16)
SFT_ACCUM=${SFT_ACCUM:-2}
if [[ "${QUICK:-0}" == "1" ]]; then N_EVAL=32; N_TRAIN=64; OUT=results_v3/llm_smoke; fi
ADAPTER=ckpt/sft_${N_TRAIN}
mkdir -p "$OUT/logs" ckpt

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('bf16 supported:', torch.cuda.is_bf16_supported())"

evaluate () {   # $1 = tag prefix, $2.. = extra args
  local tag=$1; shift
  for split in val natural_test future_test; do
    echo "== eval ${tag} on ${split}"
    python code/llm_eval.py --model "$MODEL" --data "$DATA" --split "$split" --limit "$N_EVAL" \
        --max-words "$MAX_WORDS" --out "$OUT" --tag "${tag}_${split}" "$@" \
        2>&1 | tee "$OUT/logs/${tag}_${split}.log" | tail -n 8
  done
}

# 1. Zero-shot baseline on the final data
evaluate zeroshot_1.5b

# 2. LoRA SFT (bf16 on L4/A10G/A100; falls back to fp32 on GPUs without bf16)
echo "== SFT on ${N_TRAIN} complaints"
python code/sft_lora.py --model "$MODEL" --data "$DATA" --out "$ADAPTER" --max-train "$N_TRAIN" \
    --max-words "$MAX_WORDS" --batch-size "$SFT_BS" --grad-accum "$SFT_ACCUM" --eval-every 100 \
    2>&1 | tee "$OUT/logs/sft.log" | grep -E "step|done|trainable" | tail -n 15
python code/plot_curve.py "$ADAPTER/train_log.json" "$OUT/sft_curve.pdf"
cp "$ADAPTER/train_log.json" "$OUT/sft_train_log.json"

# 3. The fine-tuned model on the same three sets
evaluate sft_1.5b --adapter "$ADAPTER"

# 4. Summary table
python - "$OUT" <<'EOF'
import json, glob, os, sys
out = sys.argv[1]
print(f"\n{'run':<36}{'n':>6}{'acc':>8}{'macroF1':>9}{'parse_fail':>12}{'min':>6}")
for f in sorted(glob.glob(f"{out}/*.json")):
    d = json.load(open(f))
    if "metrics" not in d:
        continue
    m = d["metrics"]
    print(f"{os.path.basename(f)[:-5]:<36}{m['n']:>6}{m['accuracy']:>8.3f}{m['macro_f1']:>9.3f}"
          f"{m['parse_failure_rate']:>12.3f}{m['seconds'] / 60:>6.1f}")
log = json.load(open(f"{out}/sft_train_log.json"))
print(f"\nSFT: {log['train_examples']} examples, {log['log'][-1]['step']} steps, "
      f"{log['log'][-1]['elapsed_s'] / 60:.1f} min")
EOF
echo "== done. Copy results_v3/llm/ back to your Mac, then stop the instance."
