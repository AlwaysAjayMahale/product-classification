
import sys
import json
import re
from pathlib import Path

import spacy
from spacy.language import Language
from spacy.pipeline import EntityRuler

SIZE_PATTERN = re.compile(r"\b((?:xxl|xl|xs|s|m|l|xxs|xxl)|(?:size\s*\d{1,2})|\b\d{1,2}\b)\b", re.IGNORECASE)

def make_nlp(patterns_path: str):
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.from_disk(patterns_path)
    # Add a simple custom component to find sizes via regex
    @Language.component("size_finder")
    def size_finder(doc):
        matches = []
        for m in SIZE_PATTERN.finditer(doc.text):
            span = doc.char_span(m.start(), m.end())
            if span:
                span.label_ = "SIZE"
                matches.append(span)
        doc.ents = list(doc.ents) + matches
        return doc
    nlp.add_pipe("size_finder", last=True)
    return nlp

def extract(texts, nlp):
    results = []
    for t in texts:
        doc = nlp(t)
        ents = [{"text": e.text, "label": e.label_} for e in doc.ents]
        results.append({"text": t, "entities": ents})
    return results

def main():
    if len(sys.argv) < 2:
        print("Usage: python rule_based.py 'Your product text' [patterns_path]", file=sys.stderr)
        sys.exit(1)
    text = sys.argv[1]
    patterns_path = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[1] / "data" / "patterns.jsonl")
    nlp = make_nlp(patterns_path)
    out = extract([text], nlp)[0]
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
