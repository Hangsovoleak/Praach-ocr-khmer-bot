"""Synthetic text-line generator for Cambodian official-document OCR fine-tuning.

Generates cropped text-line images plus normalized ``train.jsonl`` and ``val.jsonl``
covering:
- All Khmer consonants, dependent/independent vowels, diacritics, Khmer digits,
  and stacked subscripts (ជើងអក្សរ).
- Oversampled confusable pairs (គ/ភ, ែ/ៃ, ំ/ុំ, ដ/ត, ប/ឋ) and repeated consonants
  (ទទួល, ខេត្ត, លទ្ធផល, ...).
- Official document headers, key-value body phrases, lab/ministry terminology,
  footer disclaimers, Khmer+Arabic dates, phone numbers, URLs, and English
  accreditation lines.
- Official Khmer OS fonts (Muol Light, Siemreap, Battambang, Content) and Latin
  fonts (Times New Roman / Arial with Liberation/DejaVu fallbacks).
- Realistic degradations: JPEG compression, small footer scaling, mild blur,
  uneven lighting, slight deskew (±2°), and faint table borders.

Usage:
    python3 training/generate_synth.py --out training/data --num-train 500 --num-val 100
"""

from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_utils import normalize_khmer_label  # noqa: E402


# ---------------------------------------------------------------------------
# Font discovery (official KhmerOS + Times New Roman / Arial w/ clean fallbacks)
# ---------------------------------------------------------------------------

KHMER_FONT_CANDIDATES: dict[str, list[str]] = {
    "Khmer OS Muol Light": [
        "/usr/share/fonts/truetype/ttf-khmeros/KhmerOSmuollight.ttf",
    ],
    "Khmer OS Siemreap": [
        "/usr/share/fonts/truetype/ttf-khmeros/KhmerOSsiemreap.ttf",
    ],
    "Khmer OS Battambang": [
        "/usr/share/fonts/truetype/ttf-khmeros/KhmerOSbattambang.ttf",
    ],
    "Khmer OS Content": [
        "/usr/share/fonts/truetype/ttf-khmeros/KhmerOScontent.ttf",
    ],
}

ENGLISH_FONT_CANDIDATES: dict[str, list[str]] = {
    "Times New Roman": [
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/times.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ],
    "Arial": [
        "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/arial.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
}


def _fc_match(family: str) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["fc-match", "-f", "%{file}", family], stderr=subprocess.DEVNULL, text=True
        ).strip()
        if out and Path(out).is_file():
            return out
    except Exception:
        pass
    return None


def resolve_fonts(candidates: dict[str, list[str]]) -> list[tuple[str, str]]:
    resolved: list[tuple[str, str]] = []
    for name, paths in candidates.items():
        found = next((p for p in paths if Path(p).is_file()), None)
        if not found:
            found = _fc_match(name)
        if found:
            resolved.append((name, found))
    return resolved


# ---------------------------------------------------------------------------
# Official Cambodian document text corpora
# ---------------------------------------------------------------------------

KHMER_CONSONANTS = "កខគឃងចឆជឈញដឋឌឍណតថទធនបផពភមយរលវសហឡអ"
KHMER_INDEP_VOWELS = "ឥឦឧឩឪឫឬឭឮឯឰឱឲឳ"
KHMER_DEP_VOWELS = ["ា", "ិ", "ី", "ឹ", "ឺ", "ុ", "ូ", "ួ", "ើ", "ឿ", "ៀ", "េ", "ែ", "ៃ", "ោ", "ៅ"]
KHMER_DIACRITICS = ["ំ", "ះ", "ៈ", "៉", "៊", "់", "៌", "៍", "័", "។", "៕", "៖", "ៗ", "៛"]
KHMER_DIGITS = "០១២៣៤៥៦៧៨៩"

HEADERS_KM = [
    "ព្រះរាជាណាចក្រកម្ពុជា",
    "ជាតិ សាសនា ព្រះមហាក្សត្រ",
    "ក្រសួងអប់រំ យុវជន និងកីឡា",
    "ក្រសួងសុខាភិបាល",
    "ក្រសួងឧស្សាហកម្ម វិទ្យាសាស្ត្រ បច្ចេកវិទ្យា និងនវានុវត្តន៍",
    "ក្រសួងសេដ្ឋកិច្ច និងហិរញ្ញវត្ថុ",
    "វិទ្យាស្ថានជាតិស្តង់ដារ",
    "មជ្ឈមណ្ឌលជាតិពិសោធន៍",
    "វិញ្ញាបនបត្របញ្ជាក់ការសិក្សា",
    "របាយការណ៍លទ្ធផលវិភាគ",
    "លិខិតបញ្ជាក់អត្តសញ្ញាណ",
    "សេចក្តីជូនដំណឹង",
]

HEADERS_EN = [
    "KINGDOM OF CAMBODIA",
    "Nation Religion King",
    "OFFICIAL CERTIFICATE OF COMPLETION",
    "LABORATORY TEST REPORT",
    "MINISTRY OF HEALTH",
    "MINISTRY OF EDUCATION, YOUTH AND SPORT",
    "CERTIFICATE OF ACCREDITATION",
    "National Reference Laboratory",
]

# Oversampled confusable pairs & repeated consonants
CONFUSABLE_PHRASES_KM = [
    # គ / ភ
    "គណៈកម្មការ និងភារកិច្ច",
    "គុណភាព និងភស្តុតាង",
    "គម្រោងអភិវឌ្ឍន៍ភូមិ",
    "ភាសា និងគណិតវិទ្យា",
    "ភ្នំពេញ និងគោលដៅ",
    "សុភមង្គល គោរពច្បាប់",
    # ែ / ៃ
    "ខែ មករា ថ្ងៃទី ១៥",
    "តម្លៃសេវា និងកែប្រែ",
    "ផ្ទៃដី និងដៃគូសហការ",
    "ស្នែង ថ្លៃដើម កែសម្រួល",
    "ថ្ងៃខែឆ្នាំកំណើត",
    "ប្រពៃណី និងសិទ្ធិកែតម្រូវ",
    # ំ / ុំ
    "ជំនាញ និងជុំវិញ",
    "កុំព្យូទ័រ និងចំណាំ",
    "ប្រជុំតំណាងក្រុមហ៊ុន",
    "ដំណើរការជុំទី២",
    "ទំនួលខុសត្រូវ ក្រុមជំនុំ",
    "សំណុំឯកសារចាំបាច់",
    # ដ / ត
    "ដំណើរការ និងតំណែង",
    "ការដឹកនាំ និងតារាង",
    "ប្រតិបត្តិការ និងដំណោះស្រាយ",
    "កត្តា និងក្តីសង្ឃឹម",
    "ស្ដង់ដារ តំបន់ និងដី",
    "តម្លៃដឹកជញ្ជូន",
    # ប / ឋ
    "បរិញ្ញាបត្រ និងឋានៈ",
    "ស្ថាប័ន និងសណ្ឋាគារ",
    "បឋមសិក្សា និងមូលដ្ឋាន",
    "បណ្តុះបណ្តាល ឋានានុក្រម",
    "ឧបករណ៍ និងបច្ចេកទេស",
    "ប្រភេទ និងស្ថានភាព",
    # Repeated consonants
    "ទទួលស្គាល់លទ្ធផល",
    "ខេត្តកំពង់ចាម ខេត្តសៀមរាប",
    "ខេត្តបាត់ដំបង ខេត្តកណ្តាល",
    "លទ្ធផលពិសោធន៍ផ្លូវការ",
    "អត្តសញ្ញាណប័ណ្ណសញ្ជាតិខ្មែរ",
    "សិស្សានុសិស្ស និងបុគ្គលិក",
    "គណិតវិទ្យា និងរូបវិទ្យា",
    "ប្រព័ន្ធបច្ចេកវិទ្យាព័ត៌មាន",
    "បញ្ចប់វគ្គបណ្តុះបណ្តាល",
    "សម្ភារៈបច្ចេកទេស",
]

# Body key-value phrases & lab/ministry terminology
BODY_KV_KM = [
    "ឈ្មោះផលិតផល :",
    "គោត្តនាម-នាម :",
    "ថ្ងៃខែឆ្នាំកំណើត :",
    "លេខអត្តសញ្ញាណ :",
    "អាសយដ្ឋាន :",
    "លេខកូដគំរូ :",
    "កាលបរិច្ឆេទទទួល :",
    "លទ្ធផលវិភាគ :",
    "ស្ថានភាពអនុម័ត :",
    "សញ្ជាតិ : ខ្មែរ",
    "ភេទ : ប្រុស",
    "ភេទ : ស្រី",
    "មន្ទីរពិសោធន៍គីមី និងមីក្រូជីវសាស្ត្រ",
    "អនុលោមតាមស្តង់ដារជាតិកម្ពុជា",
    "វិញ្ញាបនបត្រនេះមានសុពលភាពរយៈពេល ៣ ឆ្នាំ",
    "អនុម័តដោយប្រធានមន្ទីរពិសោធន៍",
    "ព្រះរាជក្រឹត្យ និងអនុក្រឹត្យ",
    "សេវាសាធារណៈ និងចំណូលថវិកា",
]

# Stacked subscripts & full alphabet coverage
SUBSCRIPT_WORDS_KM = [
    "ស្ត្រី ព្រះមហាក្សត្រ អង្គភាព",
    "មន្ត្រី វិញ្ញាបនបត្រ ឧស្សាហកម្ម",
    "ក្ដី ស្រឡាញ់ ប្រវត្តិសាស្ត្រ",
    "ឥឦឧឩឪឫឬឭឮឯឰឱឲឳ",
    "កខគឃងចឆជឈញដឋឌឍណ",
    "តថទធនបផពភមយរលវសហឡអ",
    "កាកិកីកឹកឺកុកូកួកើកឿកៀកេកែកៃកោកៅ",
    "កំកះកៈក៉ក៊ក់ក៌ក៍ក័។៕៖ៗ៛",
    "០១២៣៤៥៦៧៨៩ ៛ ៥០០,០០០",
]

KH_MONTHS = ["មករា", "កុម្ភៈ", "មីនា", "មេសា", "ឧសភា", "មិថុនា", "កក្កដា", "សីហា", "កញ្ញា", "តុលា", "វិច្ឆិកា", "ធ្នូ"]
EN_ACCREDITATIONS = [
    "ISO/IEC 17025:2017 Accredited Testing Laboratory",
    "ISO 9001:2015 Certified Quality Management System",
    "Approved by National Accreditation Body of Cambodia",
    "Authorized Signatory / Director General",
    "Sample ID: LAB-2026-0045",
    "Certificate No: CERT-KH-2026-0891",
    "Total due: $125.50 on 12/03/2026",
    "Result: PASS (96.0 / 100) - Grade A+",
]

FOOTER_DISCLAIMERS_KM = [
    "ឯកសារនេះចេញដោយប្រព័ន្ធស្វ័យប្រវត្តិ មិនចាំបាច់មានត្រា។",
    "សូមផ្ទៀងផ្ទាត់ភាពត្រឹមត្រូវតាមរយៈគេហទំព័រផ្លូវការ។",
    "លទ្ធផលនេះអនុវត្តចំពោះតែគំរូដែលបានទទួលពិសោធន៍ប៉ុណ្ណោះ។",
    "ហាមថតចម្លង ឬកែប្រែដោយគ្មានការអនុញ្ញាត។",
]

FOOTER_EN = [
    "This report shall not be reproduced except in full without approval.",
    "Results apply only to the sample(s) as received.",
    "Verified Copy | Page 1 of 1",
    "Electronic signature valid under Cambodian e-commerce law.",
]


def _to_kh_digits(num: int) -> str:
    return "".join(KHMER_DIGITS[int(ch)] for ch in str(num))


def _sample_text(rng: random.Random) -> tuple[str, str, str]:
    """Return ``(text, zone, script)`` with oversampling of confusables & official phrases."""
    bucket = rng.choices(
        ["confusable", "header_km", "header_en", "body_kv", "subscript", "date_km", "en_mixed", "footer_km", "footer_en"],
        weights=[24, 10, 6, 16, 10, 8, 10, 8, 8],
        k=1,
    )[0]

    if bucket == "confusable":
        return rng.choice(CONFUSABLE_PHRASES_KM), "body", "khmer"
    if bucket == "header_km":
        return rng.choice(HEADERS_KM), "header", "khmer"
    if bucket == "header_en":
        return rng.choice(HEADERS_EN), "header", "english"
    if bucket == "body_kv":
        return rng.choice(BODY_KV_KM), "body", "khmer"
    if bucket == "subscript":
        return rng.choice(SUBSCRIPT_WORDS_KM), "body", "khmer"
    if bucket == "date_km":
        d = rng.randint(1, 28)
        m = rng.choice(KH_MONTHS)
        y = rng.randint(2020, 2030)
        return f"ភ្នំពេញ, ថ្ងៃទី {_to_kh_digits(d)} ខែ {m} ឆ្នាំ {_to_kh_digits(y)}", "body", "khmer"
    if bucket == "en_mixed":
        choice = rng.randint(0, 4)
        if choice == 0:
            return rng.choice(EN_ACCREDITATIONS), "body", "english"
        if choice == 1:
            return f"Tel: +855 {rng.randint(10, 99)}-{rng.randint(100, 999)}-{rng.randint(100, 999)}", "footer", "english"
        if choice == 2:
            return f"https://verify.gov.kh/cert/KH-{rng.randint(2023, 2027)}-{rng.randint(1000, 9999)}", "footer", "english"
        if choice == 3:
            return f"Email: registrar@institute{rng.randint(1, 9)}.edu.kh", "footer", "english"
        return f"Date: {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2022, 2028)} {rng.randint(8, 17):02d}:{rng.randint(0, 59):02d}", "footer", "english"
    if bucket == "footer_km":
        return rng.choice(FOOTER_DISCLAIMERS_KM), "footer", "khmer"
    return rng.choice(FOOTER_EN), "footer", "english"


# ---------------------------------------------------------------------------
# Rendering & realistic degradations
# ---------------------------------------------------------------------------

def _apply_degradations(img: Image.Image, rng: random.Random, *, is_footer: bool) -> tuple[Image.Image, list[str]]:
    applied: list[str] = []
    arr = np.array(img)
    h, w = arr.shape[:2]

    # Faint horizontal/vertical table border lines
    if rng.random() < 0.35:
        border_color = int(rng.randint(155, 215))
        if rng.random() < 0.7:
            y_pos = rng.choice([1, max(1, h - 2)])
            cv2.line(arr, (0, y_pos), (w, y_pos), (border_color, border_color, border_color), rng.choice([1, 2]))
        if rng.random() < 0.5:
            x_pos = rng.choice([1, max(1, w - 2)])
            cv2.line(arr, (x_pos, 0), (x_pos, h), (border_color, border_color, border_color), 1)
        applied.append("table_border")

    # Uneven lighting / shadow gradient
    if rng.random() < 0.45:
        low = rng.uniform(0.68, 0.90)
        high = rng.uniform(0.95, 1.0)
        if rng.random() < 0.5:
            grad = np.linspace(low, high, w, dtype=np.float32)[None, :, None]
        else:
            grad = np.linspace(low, high, h, dtype=np.float32)[:, None, None]
        arr = np.clip(arr.astype(np.float32) * grad, 0, 255).astype(np.uint8)
        applied.append("lighting")

    # Slight deskew (±2°)
    if rng.random() < 0.50:
        angle = rng.uniform(-2.0, 2.0)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        arr = cv2.warpAffine(arr, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        applied.append(f"skew({angle:+.2f})")

    # Mild Gaussian blur (slightly more common on small footer/compressed photos)
    if rng.random() < (0.45 if is_footer else 0.30):
        sigma = rng.uniform(0.3, 0.95)
        arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=sigma)
        applied.append("blur")

    # Light sensor noise
    if rng.random() < 0.35:
        noise_std = rng.uniform(1.5, 5.0)
        rng_np = np.random.default_rng(rng.randint(0, 10_000_000))
        arr = np.clip(arr.astype(np.float32) + rng_np.normal(0, noise_std, arr.shape), 0, 255).astype(np.uint8)
        applied.append("noise")

    out = Image.fromarray(arr)

    # JPEG compression (simulates Telegram photo / phone camera)
    if rng.random() < (0.75 if is_footer else 0.55):
        q = rng.randint(45, 88)
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
        out.load()
        applied.append(f"jpeg(q={q})")

    return out, applied


def _render_line(
    text: str,
    font_path: str,
    font_size: int,
    rng: random.Random,
) -> Image.Image:
    font = ImageFont.truetype(font_path, font_size, layout_engine=ImageFont.Layout.RAQM)
    tmp = Image.new("RGB", (8, 8), (255, 255, 255))
    td = ImageDraw.Draw(tmp)
    bbox = td.textbbox((0, 0), text, font=font)
    tw = max(8, bbox[2] - bbox[0])
    th = max(8, bbox[3] - bbox[1])
    pad_x = rng.randint(8, 18)
    pad_y = rng.randint(6, 14)

    bg_val = rng.randint(238, 255)
    fg_val = rng.randint(8, 52)
    img = Image.new("RGB", (tw + pad_x * 2, th + pad_y * 2), (bg_val, bg_val, bg_val))
    draw = ImageDraw.Draw(img)
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font, fill=(fg_val, fg_val, fg_val))
    return img


def generate_dataset(
    out_dir: Path,
    num_train: int,
    num_val: int,
    seed: int = 42,
) -> dict[str, int]:
    rng = random.Random(seed)
    kh_fonts = resolve_fonts(KHMER_FONT_CANDIDATES)
    en_fonts = resolve_fonts(ENGLISH_FONT_CANDIDATES)
    if not kh_fonts:
        raise SystemExit("No KhmerOS fonts found on system.")
    if not en_fonts:
        raise SystemExit("No English fallback fonts found on system.")

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "val": 0, "khmer": 0, "english": 0, "footer": 0}
    for split_name, count in (("train", num_train), ("val", num_val)):
        jsonl_path = out_dir / f"{split_name}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for idx in range(count):
                text, zone, script = _sample_text(rng)
                text = normalize_khmer_label(text)
                if not text:
                    continue

                if script == "khmer":
                    if zone == "header":
                        # Favor Khmer OS Muol Light for official headers
                        muol = [f for f in kh_fonts if "Muol" in f[0]]
                        font_name, font_path = rng.choice(muol or kh_fonts)
                    else:
                        body_fonts = [f for f in kh_fonts if "Muol" not in f[0]]
                        font_name, font_path = rng.choice(body_fonts or kh_fonts)
                else:
                    font_name, font_path = rng.choice(en_fonts)

                if zone == "header":
                    font_size = rng.randint(28, 42)
                elif zone == "footer":
                    font_size = rng.randint(13, 18)  # small footer scaling
                else:
                    font_size = rng.randint(22, 32)

                line_img = _render_line(text, font_path, font_size, rng)
                line_img, degradations = _apply_degradations(line_img, rng, is_footer=(zone == "footer"))

                rel_img = f"images/{split_name}_{idx:05d}.png"
                line_img.save(out_dir / rel_img)

                eval_split = "footer" if zone == "footer" else script
                record = {
                    "image": rel_img,
                    "text": text,
                    "font": font_name,
                    "zone": zone,
                    "split": eval_split,
                    "font_size": font_size,
                    "width": line_img.width,
                    "height": line_img.height,
                    "degradations": degradations,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                stats[split_name] += 1
                stats[eval_split] += 1

    meta_path = out_dir / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "seed": seed,
                "counts": stats,
                "khmer_fonts": kh_fonts,
                "english_fonts": en_fonts,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Cambodian official-document OCR lines.")
    parser.add_argument("--out", type=Path, default=Path("training/output/synth"))
    parser.add_argument("--num-train", type=int, default=200)
    parser.add_argument("--num-val", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = generate_dataset(args.out, args.num_train, args.num_val, seed=args.seed)
    print(f"Generated dataset in {args.out}: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
