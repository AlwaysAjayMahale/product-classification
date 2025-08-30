
# E-commerce NER (Named Entity Recognition)

Extract product attributes (BRAND, COLOR, SIZE, MATERIAL, CATEGORY) from titles/descriptions using a **rule-based** spaCy pipeline with `EntityRuler` + a simple regex for sizes.

## Project Structure
```
ecommerce_ner/
├── data/
│   ├── patterns.jsonl       # EntityRuler patterns (brands, colors, materials, categories)
│   └── samples.jsonl        # Example texts with gold entities for quick evaluation
├── src/
│   ├── rule_based.py        # Build pipeline and extract entities for a single input
│   ├── infer.py             # Batch inference over samples.jsonl
│   └── evaluate.py          # Simple exact-match evaluation (micro P/R/F1)
└── requirements.txt
```

## Quickstart

1) Install dependencies
```bash
pip install -r requirements.txt
```

2) Try single-text extraction
```bash
python src/rule_based.py "Nike running shoes for men, size 9, red color with breathable mesh."
```

3) Run batch inference over sample data
```bash
python src/infer.py
```

4) Evaluate (compares predictions vs gold in `data/samples.jsonl`)
```bash
python src/evaluate.py
```

## Customization
- Edit `data/patterns.jsonl` to add more brands/colors/materials/categories.
- Improve size detection by adapting the regex in `src/rule_based.py` (supports sizes like S/M/L/XL/XXL and numeric sizes).
- For multilingual input, swap `spacy.blank("en")` with the language you need and update patterns.

## Next Steps (Optional - Model Training)
This starter uses rules (fast & transparent). To train a statistical NER model:
1. Collect/annotate data (spans + labels).
2. Convert to spaCy's `.spacy` format.
3. Use `spacy init config` and `spacy train` (requires `en_core_web_sm` or a transformer).

Resources:
- https://spacy.io/usage/rule-based-matching
- https://spacy.io/usage/training
