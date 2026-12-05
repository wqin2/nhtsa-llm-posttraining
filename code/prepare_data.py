"""Build the NHTSA vehicle-system classification datasets (version 3, final project).

Input: FLAT_CMPL.txt from https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip
(tab-separated, no header, one row per complaint-component pair; field layout in CMPL.txt).

Outputs (in --out, default data_v3/):
    train.jsonl, val.jsonl, test.jsonl   balanced, stratified 80/10/10 split (cap per class)
    natural_test.jsonl                   unused complaints with the real class mix
    future_test.jsonl                    complaints received on/after --future-start (never in training)
    multi_system.jsonl                   complaints filed under several systems (for multi-label work)
    labels.json, stats.json

Changes from the milestone version (data/):
    - recall references no longer leak the label: any "(System name)" is removed, and recall /
      investigation IDs such as 24V031000 or PE25008 become [RECALL_ID] / [INVESTIGATION_ID]
    - exact duplicate narratives are removed before splitting (conflicting labels: all copies dropped)
    - "TL*" prefixes and content-free "see attached" texts are removed
    - minimum length 3 words (was 15), cap 7,000 per class (was 4,000)
    - new natural-distribution, future, and multi-system files

Usage:
    python code/prepare_data.py --input FLAT_CMPL.txt --out data_v3
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import sys

# Column positions (0-based) from the NHTSA layout file CMPL.txt (which counts from 1).
COL = {"odino": 1, "make": 3, "model": 4, "year": 5, "crash": 6, "fire": 8,
       "compdesc": 11, "ldate": 16, "cdescr": 19}

# Codes NHTSA uses in parallel for the same top-level system (both appear in every year since 2015).
MERGE = {
    "ENGINE AND ENGINE COOLING": "ENGINE",
    "SERVICE BRAKES, HYDRAULIC": "SERVICE BRAKES",
    "SERVICE BRAKES, AIR": "SERVICE BRAKES",
    "SERVICE BRAKES, ELECTRIC": "SERVICE BRAKES",
    "FUEL SYSTEM, GASOLINE": "FUEL/PROPULSION SYSTEM",
    "FUEL SYSTEM, DIESEL": "FUEL/PROPULSION SYSTEM",
    "FUEL SYSTEM, OTHER": "FUEL/PROPULSION SYSTEM",
    "VISIBILITY": "VISIBILITY/WIPER",
}
NOT_A_SYSTEM = {"UNKNOWN OR OTHER", ""}

# --- text cleaning ----------------------------------------------------------------------------
# Label leaks. NHTSA staff write recall references such as
#   "Campaign Number: 24V031000 (Structure)"  or  "NHTSA Action Number: PE25008 (Engine)".
# The name in parentheses IS the label, and each recall/investigation ID belongs to one system.
#   - any "(<NHTSA system name>)" or "(<system>:<component>)" is removed; the pattern is built
#     from the system names found in the data (see system_paren_regex)
#   - recall IDs (24V031000, 16V383, 22V-082) -> [RECALL_ID]
#   - investigation IDs (PE25008, EA-19003, DP21002, RQ ...) -> [INVESTIGATION_ID]
#   - any parenthetical right after such an ID is removed (it lists NHTSA system names)
RECALL_ID = re.compile(r"\b\d{2}[VECT]-?\d{3}(?:-?\d{3})?\b", flags=re.I)
INVESTIGATION_ID = re.compile(r"\b(?:PE|EA|DP|RQ|AQ|RP)-?\d{5}\b", flags=re.I)
# Whatever is in parentheses right after a recall/investigation ID is NHTSA's system list, e.g.
# "[RECALL_ID] (AIR BAGS, ELECTRICAL SYSTEM)"; remove it whatever it says.
AFTER_ID_PAREN = re.compile(r"(\[(?:RECALL|INVESTIGATION)_ID\])\s*\([^)]{1,120}\)")
FOIA = re.compile(
    r"(?:\S+ OF THIS DOCUMENT HAVE BEEN REDACTED TO PROTECT PERSONALLY IDENTIFIABLE "
    r"INFORMATION|INFORMATION REDACTED) PURSUANT TO THE FREEDOM OF INFORMATION ACT"
    r"(?: \(FOIA\))?,?(?: 5 U\.?S\.?C\.? 552\(B\)\(6\))?\.?", flags=re.I)
TL_PREFIX = re.compile(r"^\s*TL\*\s*")                 # prefix on NHTSA-written summaries
TAG = re.compile(r"\*[A-Z]{2}\b")                      # editor tags such as *TR, *JB
JUNK = re.compile(r"^\W*(?:PLEASE )?SEE (?:THE )?ATTACHED", flags=re.I)


def top_system(compdesc):
    system = compdesc.split(":")[0].strip().upper()
    return MERGE.get(system, system)


def system_paren_regex(system_names):
    """Matches '(Air Bags)', '( ENGINE AND ENGINE COOLING:ENGINE )' etc., for any known system name.
    Only whole names count, so an owner's '(steering angle)' is left alone."""
    names = sorted((n for n in system_names if n), key=len, reverse=True)
    alts = "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in names)   # tolerate extra spaces
    return re.compile(rf"\(\s*(?:{alts})(?:\s*:[^)]*)?\s*\)", flags=re.I)


def clean_text(text, system_paren):
    text = system_paren.sub(" ", text)
    text = RECALL_ID.sub("[RECALL_ID]", text)
    text = INVESTIGATION_ID.sub("[INVESTIGATION_ID]", text)
    text = AFTER_ID_PAREN.sub(r"\1", text)
    text = FOIA.sub(" ", text)
    text = TL_PREFIX.sub("", text)
    text = TAG.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_junk(text, n_words):
    """Content-free references to an attachment, e.g. 'SEE ATTACHED LETTER'."""
    return n_words < 15 and bool(JUNK.match(text))


# --- helpers ----------------------------------------------------------------------------------
def write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def record(c, **extra):
    out = {k: c[k] for k in ("id", "text", "make", "model", "year", "ldate", "crash", "fire")}
    out.update(extra)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="data_v3")
    ap.add_argument("--min-year", type=int, default=2015, help="keep complaints received in or after this year")
    ap.add_argument("--future-start", default="20260101",
                    help="complaints received on/after this date (YYYYMMDD) form the future test set")
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--cap", type=int, default=7000, help="max complaints per class in train+val+test")
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--natural-test-size", type=int, default=5000)
    ap.add_argument("--future-test-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    csv.field_size_limit(sys.maxsize)
    rng = random.Random(args.seed)
    stats = {"config": vars(args)}

    # 1. Stream the file; one record per complaint (ODINO), collecting its merged systems.
    complaints, n_rows, raw_names = {}, 0, set()
    with open(args.input, encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            n_rows += 1
            if len(row) <= COL["cdescr"]:
                continue
            ldate = row[COL["ldate"]]
            if not ldate[:4].isdigit() or int(ldate[:4]) < args.min_year:
                continue
            c = complaints.setdefault(row[COL["odino"]], {
                "id": row[COL["odino"]], "raw": row[COL["cdescr"]],
                "make": row[COL["make"]], "model": row[COL["model"]], "year": row[COL["year"]],
                "ldate": ldate, "crash": row[COL["crash"]] == "Y", "fire": row[COL["fire"]] == "Y",
                "systems": set()})
            c["systems"].add(top_system(row[COL["compdesc"]]))
            raw_names.add(row[COL["compdesc"]].split(":")[0].strip().upper())
    stats["rows_read"], stats["complaints_since_min_year"] = n_rows, len(complaints)

    # 2. Clean text; drop near-empty and content-free narratives.
    system_paren = system_paren_regex(raw_names | set(MERGE.values()))
    kept, dropped = [], collections.Counter()
    for c in complaints.values():
        c["text"] = clean_text(c.pop("raw"), system_paren)
        n_words = len(c["text"].split())
        if n_words < args.min_words:
            dropped["too_short"] += 1
        elif is_junk(c["text"], n_words):
            dropped["see_attached"] += 1
        else:
            kept.append(c)

    # 3. Separate single-system complaints (our task) from multi-system ones (saved for later).
    single, multi = [], []
    for c in kept:
        systems = c["systems"] - {""}
        if len(systems) == 1 and not (systems & NOT_A_SYSTEM):
            c["label"] = next(iter(systems))
            single.append(c)
        elif len(systems) > 1:
            c["systems"] = sorted(systems)
            multi.append(c)
        else:
            dropped["unknown_or_empty_system"] += 1

    # 4. Exact-duplicate narratives: keep one copy; drop all copies if their labels disagree.
    by_text = collections.defaultdict(list)
    for c in single:
        by_text[c["text"]].append(c)
    deduped = []
    for copies in by_text.values():
        if len({c["label"] for c in copies}) > 1:
            dropped["duplicate_conflicting_labels"] += len(copies)
        else:
            deduped.append(min(copies, key=lambda c: (c["ldate"], c["id"])))   # earliest copy
            dropped["duplicate_extra_copies"] += len(copies) - 1
    stats["dropped"] = dict(dropped)
    stats["single_system_after_dedup"] = len(deduped)
    stats["multi_system"] = len(multi)

    # 5. Hold out the future: complaints received on/after --future-start never enter training.
    past = [c for c in deduped if c["ldate"] < args.future_start]
    future = [c for c in deduped if c["ldate"] >= args.future_start]

    # 6. Classes = the top-K systems among past complaints.
    counts = collections.Counter(c["label"] for c in past)
    labels = sorted(lab for lab, _ in counts.most_common(args.top_k))
    stats["past_counts_top20"] = counts.most_common(20)

    # 7. Natural-distribution test FIRST: a uniform random sample of past complaints, so every class
    #    keeps its real share. (Taking it from leftovers after capping would starve small classes.)
    past_in = sorted((c for c in past if c["label"] in labels), key=lambda c: c["id"])   # reproducible order
    rng.shuffle(past_in)
    n_nat = min(args.natural_test_size, len(past_in))
    natural, rest = past_in[:n_nat], past_in[n_nat:]

    # 8. Balanced, stratified 80/10/10 split of the rest. Keep classes balanced: if the smallest class
    #    is below the cap, lower the cap to it (rounded down to 100).
    per_class = collections.defaultdict(list)
    for c in rest:
        per_class[c["label"]].append(c)
    smallest = min(len(per_class[lab]) for lab in labels)
    cap = args.cap
    if smallest < cap:
        cap = smallest // 100 * 100
        print(f"NOTE: smallest class has {smallest} complaints, so the cap is lowered from {args.cap} to {cap}")
    stats["effective_cap"] = cap
    splits = {"train": [], "val": [], "test": []}
    for lab in labels:
        items = per_class[lab][:cap]
        n = len(items) // 10
        splits["val"] += items[:n]
        splits["test"] += items[n:2 * n]
        splits["train"] += items[2 * n:]
    splits["natural_test"] = natural

    # 9. Future test: the newest complaints in the K classes, real class mix.
    future_in = sorted((c for c in future if c["label"] in labels), key=lambda c: c["id"])
    splits["future_test"] = rng.sample(future_in, min(args.future_test_size, len(future_in)))

    # 10. Safety checks: fail loudly instead of writing a leaky dataset.
    seen = {}
    for name, items in splits.items():
        for c in items:
            assert c["text"] not in seen, f"text in both {seen.get(c['text'])} and {name}: {c['text'][:80]}"
            seen[c["text"]] = name
            assert not system_paren.search(c["text"]), f"system name in parentheses left in {name}: {c['id']}"
            assert not RECALL_ID.search(c["text"]), f"recall ID left in {name}: {c['id']}"
            assert not AFTER_ID_PAREN.search(c["text"]), f"system list after an ID left in {name}: {c['id']}"
    assert all(c["ldate"] < args.future_start for s in ("train", "val", "test", "natural_test") for c in splits[s])

    # 11. Write everything.
    os.makedirs(args.out, exist_ok=True)
    for name, items in splits.items():
        rng.shuffle(items)
        write_jsonl(f"{args.out}/{name}.jsonl", [record(c, label=c["label"]) for c in items])
    write_jsonl(f"{args.out}/multi_system.jsonl", [record(c, systems=c["systems"]) for c in multi])
    with open(f"{args.out}/labels.json", "w") as f:
        json.dump(labels, f, indent=1)

    words = sorted(len(c["text"].split()) for s in ("train", "val", "test") for c in splits[s])
    stats["labels"] = labels
    stats["split_sizes"] = {k: len(v) for k, v in splits.items()}
    stats["per_class"] = {k: dict(collections.Counter(c["label"] for c in v)) for k, v in splits.items()}
    stats["median_words_main_splits"] = words[len(words) // 2]
    with open(f"{args.out}/stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: stats[k] for k in ("complaints_since_min_year", "dropped", "single_system_after_dedup",
                                           "multi_system", "labels", "split_sizes", "median_words_main_splits")},
                     indent=1))


if __name__ == "__main__":
    main()
