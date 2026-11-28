"""OCR for scanned PDFs: pages without a usable text layer are rendered to images (pypdfium2) and read with RapidOCR
(PP-OCR models on ONNX Runtime, CPU, fully local, no Tesseract install). Pages that already have text keep it.

mode: "off" = text layer only, "auto" = OCR pages whose text layer is (nearly) empty, "force" = OCR every page
(for PDFs whose text layer is garbage, e.g. a bad earlier OCR).
"""
from __future__ import annotations

import re
import threading
from io import BytesIO
from typing import Callable

MIN_CHARS = 60       # a page with fewer real characters than this is treated as scanned
# 72 dpi * 4 = 288 dpi. Measured on a Supreme Court page: 2x lost spaces between words (76% word match), 3x 84%, 4x 89.5%.
RENDER_SCALE = 4
MIN_SCORE = 0.5      # drop OCR fragments the engine itself is unsure about

_engine = None
_lock = threading.Lock()


def available() -> bool:
    try:
        import pypdfium2  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _get_engine():
    global _engine
    with _lock:
        if _engine is None:
            from rapidocr_onnxruntime import RapidOCR
            # Default max_side_len (2000 px) shrinks a 300 dpi page and runs words together: 67.6% -> 93.0% word match
            # on a simulated 300 dpi scan of a Supreme Court page when raised to 4000 (~7 s per page).
            _engine = RapidOCR(max_side_len=4000)
        return _engine


def _lines(result) -> str:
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


def ocr_image(image) -> str:
    """OCR one PIL image / numpy array."""
    import numpy as np
    result, _ = _get_engine()(np.asarray(image))
    return _lines(result)


def _real_chars(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9ऀ-ॿ]", text or ""))


def pdf_pages(data: bytes, max_pages: int | None = None, mode: str = "auto",
              report: Callable[[int, int], None] | None = None) -> tuple[list[tuple[str, bool]], int]:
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
                o = ocr_image(img)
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
