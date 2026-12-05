"""Plot SFT training/validation loss from ckpt/<run>/train_log.json."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = json.load(open(sys.argv[1]))["log"]
out = sys.argv[2] if len(sys.argv) > 2 else "results/sft_curve.pdf"
fig, ax = plt.subplots(figsize=(4.5, 3))
ax.plot([e["step"] for e in log], [e["train_loss"] for e in log], alpha=0.4, label="train")
val = [e for e in log if "val_loss" in e]
ax.plot([e["step"] for e in val], [e["val_loss"] for e in val], "o-", label="validation")
ax.set_xlabel("optimizer step"); ax.set_ylabel("answer-token loss"); ax.legend()
fig.tight_layout(); fig.savefig(out)
