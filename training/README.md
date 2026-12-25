# Training Data & Evaluation Pipeline

Standalone tooling kept separate from runtime `bot.py` and `main.py` for preparing and evaluating Khmer + English OCR fine-tuning datasets on Cambodian official documents.

## 1. Generate Synthetic Training Lines
```bash
python3 training/generate_synth.py --out training/output/synth --num-train 2000 --num-val 300 --seed 42
```
Covers all Khmer consonants, stacked subscripts (`ជើងអក្សរ`), dependent/independent vowels, diacritics, Khmer digits, oversampled confusable pairs (`គ/ភ`, `ែ/ៃ`, `ំ/ុំ`, `ដ/ត`, `ប/ឋ`), repeated consonants (`ទទួល`, `ខេត្ត`, `លទ្ធផល`), official headers, body key-value rows, lab/ministry terms, footer disclaimers, dates, phones, URLs, and English accreditation lines.

Uses `Khmer OS Muol Light`, `Khmer OS Siemreap`, `Khmer OS Battambang`, `Khmer OS Content`, and `Times New Roman` / `Arial` (falling back to metric-compatible Liberation/DejaVu fonts on Linux).

## 2. Extract Crops from Real Documents for Labeling
```bash
python3 training/extract_crops.py --input path/to/real_docs --output training/output/real_crops
```
Runs the current detector and dual Khmer/English routing over images or PDFs, saving line crops into `crops/` plus `labels_review.csv` (UTF-8 BOM for Excel) and `labels_review.jsonl`. Fill in `corrected_text` and mark `reviewed=1`.

## 3. Normalize Labels & Evaluate CER / WER
```bash
# Normalize ground-truth labels with khmernormalizer before training
python3 training/eval_cer.py --clean-labels training/output/synth/train.jsonl --out training/output/synth/train.clean.jsonl

# Baseline current ocr.py separately on Khmer, English/Numbers, and Footer splits
python3 training/eval_cer.py --data training/output/synth/val.jsonl --run-ocr --top-errors 10 --json-out training/output/baseline_metrics.json
```
