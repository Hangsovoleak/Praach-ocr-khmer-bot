"""Real-document crop & labeling helper for human-in-the-loop OCR fine-tuning.

Runs the current line detector (KhmerOCR ONNX) + dual Khmer/English routing over
a folder of real images/PDFs, saves every cropped line image, and emits reviewable
``labels_review.csv`` (UTF-8 BOM for Excel) and ``labels_review.jsonl``.

Usage:
    python3 training/extract_crops.py --input path/to/docs --output training/output/real_crops
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterator

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ocr  # noqa: E402
from text_utils import normalize_khmer_label  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
CSV_FIELDS = [
    "image",
    "source_file",
    "page",
    "line_idx",
    "box_idx",
    "zone",
    "x1",
    "y1",
    "x2",
    "y2",
    "height_px",
    "det_conf",
    "pred_lang",
    "pred_text",
    "pred_conf",
    "kh_text",
    "kh_conf",
    "en_text",
    "en_conf",
    "corrected_text",
    "reviewed",
]


def _iter_input_pages(path: Path, max_pdf_pages: int, dpi: int) -> Iterator[tuple[int, Image.Image]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        for p_idx, page_img in enumerate(ocr.render_pdf_pages(path, max_pages=max_pdf_pages, dpi=dpi), start=1):
            yield p_idx, page_img
    elif ext in IMAGE_EXTS:
        with Image.open(path) as img:
            img.load()
            yield 1, img.copy()


def extract_crops(
    input_dir: Path,
    output_dir: Path,
    *,
    min_det_conf: float = ocr.MIN_DET_CONF,
    enhance: bool = False,
    max_pdf_pages: int = ocr.MAX_PDF_PAGES,
    dpi: int = ocr.PDF_DPI,
) -> dict[str, int]:
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "labels_review.csv"
    jsonl_path = output_dir / "labels_review.jsonl"

    files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (*IMAGE_EXTS, ".pdf")
    )
    if not files:
        raise SystemExit(f"No supported images or PDFs found in {input_dir}")

    khmerocr = ocr._models.get()  # loads ONNX models once
    total_crops = 0
    total_pages = 0

    with (
        csv_path.open("w", encoding="utf-8-sig", newline="") as csv_fh,
        jsonl_path.open("w", encoding="utf-8") as jsonl_fh,
    ):
        writer = csv.DictWriter(csv_fh, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for file_path in files:
            for page_num, page_img in _iter_input_pages(file_path, max_pdf_pages, dpi):
                total_pages += 1
                prepared = ocr.preprocess_image(page_img, enhance=enhance)
                lines = khmerocr.detect(prepared)

                for line_idx, line in enumerate(lines):
                    for box_idx, box in enumerate(line):
                        if int(box[4]) != 1 or float(box[5]) < min_det_conf:
                            continue
                        crop = ocr._safe_crop(prepared, box)
                        if crop is None:
                            continue

                        kh_crop = ocr.upscale_small_crop(crop, min_height=ocr.MIN_LINE_CROP_HEIGHT)
                        en_text, en_conf = ocr.english(crop)
                        kh_res = khmerocr.recognize(kh_crop)
                        kh_text = normalize_khmer_label(kh_res["text"])
                        kh_conf = float(kh_res["text_confidence"])

                        sure_khmer = kh_conf >= ocr.KH_SURE_CONF and en_conf < ocr.EN_OVERRIDE_CONF
                        if (
                            en_conf >= ocr.EN_MIN_CONF
                            and not sure_khmer
                            and any(c.isascii() and c.isalnum() for c in en_text)
                        ):
                            pred_text, pred_conf, pred_lang = en_text.strip(), en_conf, "english"
                        else:
                            pred_text, pred_conf, pred_lang = kh_text, kh_conf, "khmer"

                        total_crops += 1
                        rel_crop = f"crops/{file_path.stem}_p{page_num:02d}_l{line_idx:02d}_b{box_idx:02d}.png"
                        crop.save(output_dir / rel_crop)

                        x1, y1, x2, y2 = (round(float(v), 1) for v in box[:4])
                        zone = ocr.classify_zone((x1, y1, x2, y2), prepared.height)
                        row = {
                            "image": rel_crop,
                            "source_file": file_path.name,
                            "page": page_num,
                            "line_idx": line_idx,
                            "box_idx": box_idx,
                            "zone": zone,
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "height_px": crop.height,
                            "det_conf": round(float(box[5]), 3),
                            "pred_lang": pred_lang,
                            "pred_text": pred_text,
                            "pred_conf": round(pred_conf, 3),
                            "kh_text": kh_text,
                            "kh_conf": round(kh_conf, 3),
                            "en_text": en_text.strip(),
                            "en_conf": round(en_conf, 3),
                            "corrected_text": "",
                            "reviewed": 0,
                        }
                        writer.writerow(row)
                        jsonl_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {"files": len(files), "pages": total_pages, "crops": total_crops}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract line crops and OCR predictions for human review.")
    parser.add_argument("--input", type=Path, required=True, help="Folder of images/PDFs")
    parser.add_argument("--output", type=Path, default=Path("training/output/real_crops"))
    parser.add_argument("--min-det-conf", type=float, default=ocr.MIN_DET_CONF)
    parser.add_argument("--enhance", action="store_true")
    parser.add_argument("--max-pdf-pages", type=int, default=ocr.MAX_PDF_PAGES)
    parser.add_argument("--dpi", type=int, default=ocr.PDF_DPI)
    args = parser.parse_args()

    stats = extract_crops(
        args.input,
        args.output,
        min_det_conf=args.min_det_conf,
        enhance=args.enhance,
        max_pdf_pages=args.max_pdf_pages,
        dpi=args.dpi,
    )
    print(f"Extracted crops to {args.output}: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
