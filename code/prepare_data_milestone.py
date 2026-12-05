"""Build a single-label vehicle-system classification dataset from NHTSA complaints.

Input: FLAT_CMPL.txt from https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip
(tab-separated, no header, one row per complaint-component pair).

Usage:
    python prepare_data.py --input FLAT_CMPL.txt --out data --min-year 2015
"""
import argparse
import collections
import csv
import json
import random
import re
import sys

# Column positions (0-based) from the NHTSA complaints file layout (CMPL.txt).
COL = {"odino": 1, "make": 3, "model": 4, "year": 5, "crash": 6, "fire": 8,
       "compdesc": 11, "ldate": 16, "cdescr": 19}

# Merge codes that NHTSA uses in parallel for the same top-level system. Both members of each
# pair appear in every year since 2015, so they are overlapping codes, not a taxonomy change.
MERGE = {"SERVICE BRAKES, HYDRAULIC": "SERVICE BRAKES", "SERVICE BRAKES, AIR": "SERVICE BRAKES",
         "SERVICE BRAKES, ELECTRIC": "SERVICE BRAKES",
         "ENGINE AND ENGINE COOLING": "ENGINE",
         "FUEL SYSTEM, GASOLINE": "FUEL/PROPULSION SYSTEM", "FUEL SYSTEM, DIESEL": "FUEL/PROPULSION SYSTEM",
         "FUEL SYSTEM, OTHER": "FUEL/PROPULSION SYSTEM",
         "VISIBILITY": "VISIBILITY/WIPER"}
DROP = {"UNKNOWN OR OTHER", ""}


def top_system(compdesc):
    system = compdesc.split(":")[0].strip().upper()
    return MERGE.get(system, system)


def clean_text(text):
    text = re.sub(r"(?:\S+ OF THIS DOCUMENT HAVE BEEN REDACTED TO PROTECT PERSONALLY IDENTIFIABLE "
                  r"INFORMATION|INFORMATION REDACTED) PURSUANT TO THE FREEDOM OF INFORMATION ACT"
                  r"(?: \(FOIA\))?,?(?: 5 U\.?S\.?C\.? 552\(B\)\(6\))?\.?", " ", text, flags=re.I)  # FOIA boilerplate
    text = re.sub(r"\*[A-Z]{2}\b", " ", text)          # NHTSA editor tags such as *TR, *JB
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--min-year", type=int, default=2015, help="keep complaints received in or after this year")
    ap.add_argument("--top-k", type=int, default=12, help="number of most frequent systems to keep")
    ap.add_argument("--max-per-class", type=int, default=4000)
    ap.add_argument("--min-words", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    csv.field_size_limit(sys.maxsize)

    complaints = {}   # odino -> dict
    n_rows = 0
    with open(args.input, encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            n_rows += 1
            if len(row) <= COL["cdescr"]:
                continue
            if n_rows <= 3:   # show the first rows so the column mapping can be checked
                print("sample row:", {k: row[i][:60] for k, i in COL.items()})
            ldate = row[COL["ldate"]]
            if not ldate[:4].isdigit() or int(ldate[:4]) < args.min_year:
                continue
            odino = row[COL["odino"]]
            entry = complaints.setdefault(odino, {
                "id": odino, "text": clean_text(row[COL["cdescr"]]),
                "make": row[COL["make"]], "model": row[COL["model"]], "year": row[COL["year"]],
                "crash": row[COL["crash"]] == "Y", "fire": row[COL["fire"]] == "Y",
                "systems": set()})
            entry["systems"].add(top_system(row[COL["compdesc"]]))

    n_total = len(complaints)
    single = [c for c in complaints.values()
              if len(c["systems"]) == 1 and not (c["systems"] & DROP)
              and len(c["text"].split()) >= args.min_words]
    for c in single:
        c["label"] = c.pop("systems").pop()
    counts = collections.Counter(c["label"] for c in single)
    labels = sorted(lab for lab, _ in counts.most_common(args.top_k))

    rng = random.Random(args.seed)
    rng.shuffle(single)
    per_class = collections.defaultdict(list)
    for c in single:
        if c["label"] in labels and len(per_class[c["label"]]) < args.max_per_class:
            per_class[c["label"]].append(c)

    splits = {"train": [], "val": [], "test": []}
    for lab, items in per_class.items():       # stratified 80/10/10 split by complaint
        n = len(items)
        n_val, n_test = n // 10, n // 10
        splits["val"] += items[:n_val]
        splits["test"] += items[n_val:n_val + n_test]
        splits["train"] += items[n_val + n_test:]

    import os
    os.makedirs(args.out, exist_ok=True)
    for name, items in splits.items():
        rng.shuffle(items)
        with open(f"{args.out}/{name}.jsonl", "w") as f:
            for c in items:
                f.write(json.dumps(c) + "\n")
    with open(f"{args.out}/labels.json", "w") as f:
        json.dump(labels, f, indent=1)

    words = [len(c["text"].split()) for s in splits.values() for c in s]
    stats = {
        "rows_read": n_rows, "complaints_after_date_filter": n_total,
        "single_system_complaints": len(single),
        "kept_per_class": {lab: len(per_class[lab]) for lab in labels},
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "median_words": sorted(words)[len(words) // 2] if words else 0,
        "all_system_counts_top20": counts.most_common(20),
    }
    with open(f"{args.out}/stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
