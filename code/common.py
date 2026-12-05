"""Shared helpers: data loading, prompts, output parsing, and metrics."""
import json
import re

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

SYSTEM_PROMPT = (
    "You are an automotive failure analyst. Read a vehicle owner's complaint and "
    "identify the vehicle system that failed. Answer with JSON only."
)


def pick_dtype(training=False):
    """bf16 on GPUs that support it (A100, L4, A10G, H100); otherwise fp16 for inference and
    fp32 for training (e.g. Colab's T4), and fp32 on CPU."""
    import torch
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32 if training else torch.float16
    return torch.float32


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_labels(data_dir):
    with open(f"{data_dir}/labels.json") as f:
        return json.load(f)


def build_messages(text, labels, shots=()):
    """Chat messages for one complaint. `shots` is a list of (text, label) examples."""
    options = "\n".join(f"- {lab}" for lab in labels)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s_text, s_label in shots:
        msgs.append({"role": "user", "content": _user_turn(s_text, options)})
        msgs.append({"role": "assistant", "content": format_answer(s_label)})
    msgs.append({"role": "user", "content": _user_turn(text, options)})
    return msgs


def _user_turn(text, options):
    return (
        f"Complaint:\n{text}\n\nChoose exactly one system from this list:\n{options}\n\n"
        'Respond as {"system": "<one system from the list>"}'
    )


def format_answer(label):
    return json.dumps({"system": label})


def parse_answer(output, labels):
    """Return a label from `labels`, or None if the output cannot be parsed."""
    match = re.search(r"\{.*?\}", output, flags=re.S)
    if match:
        try:
            value = str(json.loads(match.group(0)).get("system", "")).strip().upper()
            if value in labels:
                return value
        except (json.JSONDecodeError, AttributeError):
            pass
    # Lenient fallback: the longest label that appears verbatim in the output.
    upper = output.upper()
    hits = [lab for lab in labels if lab in upper]
    return max(hits, key=len) if hits else None


def metrics(gold, pred, labels):
    """Accuracy and macro-F1. Unparseable predictions (None) count as wrong."""
    pred_filled = [p if p is not None else "__INVALID__" for p in pred]
    return {
        "n": len(gold),
        "accuracy": float(accuracy_score(gold, pred_filled)),
        "macro_f1": float(f1_score(gold, pred_filled, labels=labels, average="macro", zero_division=0)),
        "parse_failure_rate": float(np.mean([p is None for p in pred])),
    }


def save_confusion(gold, pred, labels, path_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred_filled = [p if p is not None else "__INVALID__" for p in pred]
    cm = confusion_matrix(gold, pred_filled, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    short = [lab[:18] for lab in labels]
    ax.set_xticks(range(len(labels)), short, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels)), short, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path_png, dpi=200)
    plt.close(fig)
