
import json
from pathlib import Path
from collections import Counter
from rule_based import make_nlp, extract

def normalize_entity(e):
    return (e["label"], e["text"].strip().lower())

def main():
    data_path = Path(__file__).resolve().parents[1] / "data" / "samples.jsonl"
    patterns_path = Path(__file__).resolve().parents[1] / "data" / "patterns.jsonl"
    gold = []
    texts = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])
            gold.append([normalize_entity(e) for e in obj["entities"]])

    nlp = make_nlp(str(patterns_path))
    pred_raw = extract(texts, nlp)
    pred = [[normalize_entity(e) for e in item["entities"]] for item in pred_raw]

    # Compute micro P/R/F1
    tp = fp = fn = 0
    for g, p in zip(gold, pred):
        g_counts = Counter(g)
        p_counts = Counter(p)
        # True positives = overlap counts
        for ent, cnt in (g_counts & p_counts).items():
            tp += cnt
        # False positives
        for ent, cnt in (p_counts - g_counts).items():
            fp += cnt
        # False negatives
        for ent, cnt in (g_counts - p_counts).items():
            fn += cnt

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(json.dumps({
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3)
    }, indent=2))

if __name__ == "__main__":
    main()
