from flask import Flask, request, render_template_string, abort
import os, io, base64
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import numpy as np
import easyocr

app = Flask(__name__)

# OCR config
reader = easyocr.Reader(['th'], gpu=False)
ALLOWLIST = "".join(chr(c) for c in range(0x0E01, 0x0E3B)) + "0123456789"

# Fonts
FONT_TH = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf", 22)
FONT_EN = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)

def pil_to_base64(img, quality=90):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")

def preprocess(img):
    img2 = ImageEnhance.Contrast(img).enhance(1.25)
    img2 = img2.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=3))
    return np.array(img2)

def run_easyocr(arr):
    """Run EasyOCR with predefined settings."""
    return reader.readtext(
        arr,
        detail=1,
        paragraph=False,
        contrast_ths=0.15,
        adjust_contrast=1.3,
        text_threshold=0.35,
        low_text=0.15,
        link_threshold=0.35,
        allowlist=ALLOWLIST,
        decoder="beamsearch",
        rotation_info=[0, 90, -90],
    )

def run_ocr(img):
    arr = preprocess(img)
    return run_easyocr(arr)

def draw_mixed_text(draw, pos, text, fill=(255,255,255)):
    x, y = pos
    for ch in text:
        font = FONT_TH if '\u0E00' <= ch <= '\u0E7F' else FONT_EN
        draw.text((x, y), ch, font=font, fill=fill)
        x += font.getlength(ch)

def draw_annotation(img, results, raw_text):
    draw = ImageDraw.Draw(img)
    for bbox, text, _ in results:
        pts = [(int(x), int(y)) for x, y in bbox]
        draw.polygon(pts, outline=(60,180,220))
        draw_mixed_text(draw, (pts[0][0], max(pts[0][1]-26,0)), text, fill=(60,180,220))

HTML = """<!doctype html>
<title>OCR</title>
<h1>Upload</h1>
<form method=post enctype=multipart/form-data>
<input type=file name=image required>
<input type=submit value=OCR>
</form>
{% if result_b64 %}
<img src="data:image/jpeg;base64,{{ result_b64 }}">
<p>OCR: {{ raw_text }}</p>
{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        f = request.files.get("image")
        if not f: return abort(400, "No file")
        img = Image.open(f.stream).convert("RGB")
        results = run_ocr(img)
        # TODO #2: Set a confidence threshold for filtering OCR results
        # Example: Keep only text with confidence > 0.4
        # raw_text = " ".join(t for _, t, p in results if p > 0.4)

        # Current code (no filtering): display all detected text with their confidence
        raw_text = "\n".join(f"[{t}, {p.item():.3f}]" for _, t, p in results)
        draw_annotation(img, results, raw_text)
        return render_template_string(HTML, result_b64=pil_to_base64(img), raw_text=raw_text)
    return render_template_string(HTML)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
