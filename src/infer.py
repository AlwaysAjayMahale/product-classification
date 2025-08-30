
import json
from pathlib import Path
from rule_based import make_nlp, extract

def main():
    data_path = Path(__file__).resolve().parents[1] / "data" / "samples.jsonl"
    patterns_path = Path(__file__).resolve().parents[1] / "data" / "patterns.jsonl"
    texts = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])
    nlp = make_nlp(str(patterns_path))
    results = extract(texts, nlp)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
