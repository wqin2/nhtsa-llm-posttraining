"""Baselines: majority class and TF-IDF + logistic regression (C tuned on validation macro-F1).

Scores the tuned model on validation and on every extra evaluation set the dataset has
(natural_test: real class mix; future_test: complaints newer than the training data).
The balanced test set is scored only with --eval-test (final report).

Usage: python code/baseline_tfidf.py --data data_v3 --out results_v3
"""
import argparse
import collections
import json
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import load_jsonl, load_labels, metrics, save_confusion

EXTRA_SETS = ("natural_test", "future_test")   # scored whenever the file exists in --data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v3")
    ap.add_argument("--out", default="results_v3")
    ap.add_argument("--eval-test", action="store_true", help="also score the balanced test set (final report only)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    labels = load_labels(args.data)
    train = load_jsonl(f"{args.data}/train.jsonl")
    sets = {"val": load_jsonl(f"{args.data}/val.jsonl")}
    sets.update({s: load_jsonl(f"{args.data}/{s}.jsonl") for s in EXTRA_SETS
                 if os.path.exists(f"{args.data}/{s}.jsonl")})
    if args.eval_test:
        sets["test"] = load_jsonl(f"{args.data}/test.jsonl")
    y_tr = [c["label"] for c in train]
    gold = {s: [c["label"] for c in d] for s, d in sets.items()}

    # Majority class: predict the most common training label everywhere.
    majority = collections.Counter(y_tr).most_common(1)[0][0]
    results = {"majority": {s: metrics(g, [majority] * len(g), labels) for s, g in gold.items()}}

    # TF-IDF features, fitted on training text only.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)
    X_tr = vec.fit_transform([c["text"] for c in train])
    X = {s: vec.transform([c["text"] for c in d]) for s, d in sets.items()}

    # Tune C on validation only; the other sets never influence any choice.
    best = None
    for C in (0.3, 1.0, 3.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
        m = metrics(gold["val"], list(clf.predict(X["val"])), labels)
        print(f"C={C}: val macro-F1={m['macro_f1']:.3f} acc={m['accuracy']:.3f}")
        if best is None or m["macro_f1"] > best[1]["macro_f1"]:
            best = (clf, m, C)
    clf, _, C = best

    results["tfidf_logreg"] = {"C": C}
    for s in sets:
        pred = list(clf.predict(X[s]))
        results["tfidf_logreg"][s] = metrics(gold[s], pred, labels)
        save_confusion(gold[s], pred, labels, f"{args.out}/confusion_tfidf_{s}.png", f"TF-IDF + logistic regression ({s})")

    with open(f"{args.out}/baselines.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nTF-IDF (C={C})")
    for s, m in results["tfidf_logreg"].items():
        if s != "C":
            print(f"  {s:<13} n={m['n']:<5} acc={m['accuracy']:.3f}  macro-F1={m['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
