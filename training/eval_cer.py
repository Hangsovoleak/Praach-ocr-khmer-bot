"""Khmer Unicode hygiene & split-level CER/WER evaluator for OCR training runs.

Modes:
1. Normalize labels before training:
       python3 training/eval_cer.py --clean-labels val.jsonl --out val.clean.jsonl
2. Evaluate predictions from JSONL field or external predictions file:
       python3 training/eval_cer.py --data val.jsonl --pred-field pred_text
3. Run live current ocr.py recognizer on cropped line images:
       python3 training/eval_cer.py --data val.jsonl --run-ocr --top-errors 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from text_utils import classify_eval_split, normalize_khmer_label  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def clean_labels_file(in_path: Path, out_path: Path, *, full_khmernormalizer: bool = False) -> dict[str, int]:
    rows = _read_jsonl(in_path)
    changed = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            key = "corrected_text" if row.get("corrected_text") else "text"
            if key in row and row[key]:
                orig = str(row[key])
                norm = normalize_khmer_label(orig, use_full_khmernormalizer=full_khmernormalizer)
                if norm != orig:
                    changed += 1
                row[key] = norm
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"total": len(rows), "changed": changed}


def _recognize_crop(img_path: Path, language_mode: str = "auto") -> str:
    import ocr  # noqa: PLC0415

    khmerocr = ocr._models.get()
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        kh_crop = ocr.upscale_small_crop(img, min_height=ocr.MIN_LINE_CROP_HEIGHT)
        if language_mode == "khmer":
            return khmerocr.recognize(kh_crop)["text"]
        if language_mode == "english":
            return ocr.english(img)[0]
        en_text, en_conf = ocr.english(img)
        kh_res = khmerocr.recognize(kh_crop)
        kh_text, kh_conf = kh_res["text"], float(kh_res["text_confidence"])
        sure_khmer = kh_conf >= ocr.KH_SURE_CONF and en_conf < ocr.EN_OVERRIDE_CONF
        if en_conf >= ocr.EN_MIN_CONF and not sure_khmer and any(c.isascii() and c.isalnum() for c in en_text):
            return en_text
        return kh_text


def _safe_error_rates(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return {"count": 0, "cer": None, "wer": None}
    rs = [r for r, _ in pairs]
    hs = [h for _, h in pairs]
    return {
        "count": len(pairs),
        "cer": round(float(jiwer_cer(rs, hs)), 4),
        "wer": round(float(jiwer_wer(rs, hs)), 4),
    }


def evaluate(
    data_path: Path,
    *,
    pred_field: str = "pred_text",
    preds_path: Optional[Path] = None,
    run_ocr: bool = False,
    language_mode: str = "auto",
    top_errors: int = 10,
    full_khmernormalizer: bool = False,
) -> dict[str, Any]:
    rows = _read_jsonl(data_path)
    pred_map: dict[str, str] = {}
    if preds_path is not None:
        for pr in _read_jsonl(preds_path):
            if "image" in pr:
                pred_map[pr["image"]] = str(pr.get(pred_field) or pr.get("text") or "")

    buckets: dict[str, tuple[list[str], list[str]]] = {
        "overall": ([], []),
        "khmer": ([], []),
        "english": ([], []),
        "footer": ([], []),
    }
    sample_errors: list[dict[str, Any]] = []
    base_dir = data_path.parent

    for row in rows:
        raw_gt = str(row.get("corrected_text") or row.get("text") or row.get("gt") or "")
        gt = normalize_khmer_label(raw_gt, use_full_khmernormalizer=full_khmernormalizer)
        if not gt:
            continue

        img_rel = row.get("image", "")
        if run_ocr:
            raw_pred = _recognize_crop(base_dir / img_rel, language_mode=language_mode)
        elif preds_path is not None:
            raw_pred = pred_map.get(img_rel, "")
        else:
            raw_pred = str(row.get(pred_field) or "")
        pred = normalize_khmer_label(raw_pred, use_full_khmernormalizer=full_khmernormalizer)

        split = classify_eval_split(row)
        buckets["overall"][0].append(gt)
        buckets["overall"][1].append(pred)
        buckets[split][0].append(gt)
        buckets[split][1].append(pred)

        sample_cer = float(jiwer_cer(gt, pred)) if gt else 0.0
        if sample_cer > 0:
            sample_errors.append({
                "image": img_rel,
                "split": split,
                "cer": round(sample_cer, 4),
                "gt": gt,
                "pred": pred,
            })

    metrics = {name: _safe_error_rates(rs, hs) for name, (rs, hs) in buckets.items()}
    sample_errors.sort(key=lambda x: x["cer"], reverse=True)
    return {
        "data": str(data_path),
        "metrics": metrics,
        "worst_samples": sample_errors[:top_errors],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize Khmer labels and evaluate CER/WER by split.")
    parser.add_argument("--clean-labels", type=Path, help="Input JSONL to normalize")
    parser.add_argument("--out", type=Path, help="Output JSONL for --clean-labels")
    parser.add_argument("--data", type=Path, help="Validation/test JSONL to evaluate")
    parser.add_argument("--preds", type=Path, help="Optional separate predictions JSONL")
    parser.add_argument("--pred-field", default="pred_text")
    parser.add_argument("--run-ocr", action="store_true", help="Run current ocr.py recognizer on each crop")
    parser.add_argument("--lang-mode", default="auto", choices=("auto", "khmer", "english"))
    parser.add_argument("--top-errors", type=int, default=10)
    parser.add_argument("--json-out", type=Path, help="Save metrics JSON to file")
    parser.add_argument("--full-khmernormalizer", action="store_true", help="Apply full khmernormalizer.normalize() first")
    args = parser.parse_args()

    if args.clean_labels:
        out_path = args.out or args.clean_labels.with_suffix(".clean.jsonl")
        stats = clean_labels_file(args.clean_labels, out_path, full_khmernormalizer=args.full_khmernormalizer)
        print(f"Normalized labels -> {out_path}: {json.dumps(stats)}")
        if not args.data:
            return

    if not args.data:
        parser.error("Provide --clean-labels and/or --data.")

    report = evaluate(
        args.data,
        pred_field=args.pred_field,
        preds_path=args.preds,
        run_ocr=args.run_ocr,
        language_mode=args.lang_mode,
        top_errors=args.top_errors,
        full_khmernormalizer=args.full_khmernormalizer,
    )

    print(f"\n=== CER / WER Evaluation: {report['data']} ===")
    for split in ("overall", "khmer", "english", "footer"):
        m = report["metrics"][split]
        if m["count"] == 0:
            print(f"  {split:8s}: n=0")
        else:
            print(f"  {split:8s}: n={m['count']:4d}  CER={m['cer']:.4f}  WER={m['wer']:.4f}")

    if report["worst_samples"]:
        print(f"\nTop {len(report['worst_samples'])} errors:")
        for e in report["worst_samples"]:
            print(f"  [{e['split']:7s}] cer={e['cer']:.3f} {e['image']} | gt={e['gt']!r} | pred={e['pred']!r}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved metrics -> {args.json_out}")


if __name__ == "__main__":
    main()
