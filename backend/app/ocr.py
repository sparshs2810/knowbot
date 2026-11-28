"""OCR for scanned PDFs and images, fully local.

Engines (benchmarked 2026-11-28 on 4 scanned court/arXiv pages + 1 simulated phone photo, words recovered):
  docTR (fast_base detector + PARSeq recognizer, GPU)  scans 98.5%  photo 97.7%  0.6-0.8 s/page   <- default
  RapidOCR (PP-OCRv4, CPU)                              scans 93.9%  photo 63.4%  1.3-5.6 s/page   <- fallback
  Qwen2.5-VL 7B via Ollama                              scans 98.0%  photo 96.9%  9-14 s/page, but it invented
                                                        text and silently dropped a sentence -> not used.
Set KB_OCR_ENGINE=doctr|rapidocr to choose; default uses docTR when installed, else RapidOCR.

PDF mode: "off" = text layer only, "auto" = OCR pages whose text layer is (nearly) empty, "force" = OCR every page
(for PDFs whose text layer is garbage, e.g. a bad earlier OCR). Images are always OCR'd.
"""
from __future__ import annotations

import os
import re
import threading
from io import BytesIO
from typing import Callable

MIN_CHARS = 60       # a page with fewer real characters than this is treated as scanned
RENDER_SCALE = 4     # 288 dpi: lower scales made RapidOCR run words together
MIN_SCORE = 0.5      # RapidOCR: drop fragments the engine itself is unsure about
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

_engines: dict[str, object] = {}
_lock = threading.Lock()


def _has(mod: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(mod) is not None


def default_engine() -> str:
    want = os.getenv("KB_OCR_ENGINE", "").lower()
    if want in ("doctr", "rapidocr"):
        return want
    return "doctr" if _has("doctr") else "rapidocr"


def available() -> bool:
    return _has("pypdfium2") and (_has("doctr") or _has("rapidocr_onnxruntime"))


# ---------------------------------------------------------------- engines

def _doctr():
    if "doctr" not in _engines:
        import torch
        from doctr.models import ocr_predictor
        m = ocr_predictor(det_arch="fast_base", reco_arch="parseq", pretrained=True,
                          assume_straight_pages=False, export_as_straight_boxes=True)  # handles tilted photos
        _engines["doctr"] = m.cuda() if torch.cuda.is_available() else m
    return _engines["doctr"]


def _rapid():
    if "rapidocr" not in _engines:
        from rapidocr_onnxruntime import RapidOCR
        # Default max_side_len (2000 px) shrinks a 300 dpi page and runs words together (67.6% -> 93.0% words at 4000).
        _engines["rapidocr"] = RapidOCR(max_side_len=4000)
    return _engines["rapidocr"]


def _rapid_lines(result) -> str:
    """RapidOCR returns [box, text, score] fragments; rebuild lines in reading order (top-to-bottom, left-to-right)."""
    frags = []
    for box, text, score in result or []:
        if float(score) < MIN_SCORE or not text.strip():
            continue
        ys, xs = [p[1] for p in box], [p[0] for p in box]
        frags.append({"y": (min(ys) + max(ys)) / 2, "h": max(ys) - min(ys), "x": min(xs), "t": text.strip()})
    if not frags:
        return ""
    frags.sort(key=lambda f: (f["y"], f["x"]))
    med_h = sorted(f["h"] for f in frags)[len(frags) // 2] or 10
    lines, cur = [], [frags[0]]
    for f in frags[1:]:
        if abs(f["y"] - sum(c["y"] for c in cur) / len(cur)) <= med_h * 0.5:
            cur.append(f)
        else:
            lines.append(cur)
            cur = [f]
    lines.append(cur)
    return "\n".join(" ".join(c["t"] for c in sorted(line, key=lambda c: c["x"])) for line in lines)


def ocr_image(image, engine: str | None = None) -> str:
    """OCR one PIL image / numpy array with the chosen (or default) engine."""
    import numpy as np
    engine = engine or default_engine()
    arr = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
    with _lock:  # one page at a time: the GPU and the models are shared by every request
        if engine == "doctr":
            import torch
            with torch.inference_mode():
                return _doctr()([arr]).render().strip()
        result, _ = _rapid()(arr)
        return _rapid_lines(result)


def _real_chars(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9ऀ-ॿ]", text or ""))


# ---------------------------------------------------------------- files

def pdf_pages(data: bytes, max_pages: int | None = None, mode: str = "auto",
              report: Callable[[int, int], None] | None = None, engine: str | None = None) -> tuple[list[tuple[str, bool]], int]:
    """Returns ([(page_text, was_ocr), ...] for the first max_pages pages, total page count)."""
    from pypdf import PdfReader
    try:
        reader = PdfReader(BytesIO(data))
        total = len(reader.pages)
        texts = [(p.extract_text() or "") for p in reader.pages[:max_pages or total]]
    except Exception:
        total, texts = 0, []
    if mode == "off" or not available():
        return [(t, False) for t in texts], total
    import pypdfium2 as pdfium
    try:
        pdf = pdfium.PdfDocument(data)
    except Exception:
        return [(t, False) for t in texts], total
    total = total or len(pdf)
    if not texts:  # pypdf could not parse it: OCR everything pdfium can render
        texts = [""] * min(len(pdf), max_pages or len(pdf))
    out = []
    for i, t in enumerate(texts):
        if report:
            report(i, len(texts))
        if mode == "force" or _real_chars(t) < MIN_CHARS:
            try:
                img = pdf[i].render(scale=RENDER_SCALE).to_pil()
                o = ocr_image(img, engine)
                # auto: the page had (almost) no text, so any OCR text is better. force: the text layer is distrusted,
                # so use the OCR unless it clearly read much less of the page.
                if (mode == "force" and _real_chars(o) >= 0.6 * _real_chars(t)) or _real_chars(o) > _real_chars(t):
                    out.append((o, True))
                    continue
            except Exception:
                pass
        out.append((t, False))
    pdf.close()
    return out, total


def image_pages(data: bytes, report: Callable[[int, int], None] | None = None) -> list[tuple[str, bool]]:
    """OCR an image file (multi-page TIFFs give one page per frame). Phone photos are turned upright via their EXIF tag."""
    from PIL import Image, ImageOps, ImageSequence
    img = Image.open(BytesIO(data))
    frames = [f.copy() for f in ImageSequence.Iterator(img)]
    out = []
    for i, f in enumerate(frames):
        if report:
            report(i, len(frames))
        f = ImageOps.exif_transpose(f).convert("RGB")
        if max(f.size) < 1200:  # small screenshots: enlarge so small letters are big enough to read
            k = 1200 / max(f.size)
            f = f.resize((int(f.width * k), int(f.height * k)), Image.LANCZOS)
        out.append((ocr_image(f), True))
    return out


def read_file(name: str, data: bytes, mode: str = "auto", report: Callable[[int, int], None] | None = None) -> list[tuple[str, bool]]:
    """Text of a PDF or image, one entry per page: [(text, was_ocr)]."""
    ext = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
    if ext in IMAGE_EXTS:
        return image_pages(data, report)
    if ext == ".pdf":
        return pdf_pages(data, None, mode, report)[0]
    raise ValueError("Supported: PDF, PNG, JPG, TIFF, BMP, WEBP")
