import os, json, re, base64
import fitz
from flask import Flask, request, jsonify, send_file, send_from_directory
from openai import OpenAI
from io import BytesIO

NVIDIA_API_KEY  = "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"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL    = "meta/llama-3.3-70b-instruct"

app = Flask(__name__, static_folder="static")
_session = {}

def get_client():
    return OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)

def extract_text(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    out = ""
    for i, page in enumerate(doc):
        out += f"--- PAGE {i+1} ---\n{page.get_text()}\n\n"
    return out

def detect_pii(text, hint=""):
    system = """You are a medical document redaction assistant.
Return ONLY raw JSON — no markdown, no explanation. Start with { and end with }.

Format: {"patientName":"NAME","textToRedact":["string1","string2"]}

Rules — include ONLY these in textToRedact:
- Patient full name exactly as printed (e.g. "EMYR RHYS ANSLOW")
- Patient first name alone if used in body text (e.g. "Emyr")
- Patient surname alone if used (e.g. "Anslow")
- Name+DoB header string if present (e.g. "EMYR RHYS ANSLOW[DoB:13-Mar-2009]")
- Date of birth only (e.g. "13-Mar-2009", "13/03/2009")
- NHS number only (e.g. "701 182 4421", "701-182-4421", "7011824421")
- Home address lines: street/house name, village, town — each as a separate entry
- Postcode (e.g. "SY25 6AB")
- Salutation (e.g. "Mr. Anslow")

DO NOT include: dates of appointments, year ranges like 2022-2023, medical terms,
common words, hospital names, doctor names."""

    user = (f"Patient name hint: {hint}\n\n" if hint else "") + f"PDF text:\n{text[:12000]}"
    client = get_client()
    resp = client.chat.completions.create(
        model=NVIDIA_MODEL,
        messages=[{"role":"system","content":system},{"role":"user","content":user}],
        max_tokens=600, temperature=0.0,
    )
    raw = resp.choices[0].message.content.strip()
    for s in [raw, raw.strip("```json").strip("```").strip()]:
        try: return json.loads(s)
        except: pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try: return json.loads(m.group(0))
        except: pass
    nm = re.search(r'"patientName"\s*:\s*"([^"]+)"', raw)
    am = re.search(r'"textToRedact"\s*:\s*\[([\s\S]*?)\]', raw)
    items = [x.group(1) for x in re.finditer(r'"([^"]+)"', am.group(1))] if am else []
    return {"patientName": nm.group(1) if nm else "Unknown", "textToRedact": items}


def find_boxes(pdf_bytes, targets):
    """Exact match only via PyMuPDF search_for. Returns raw rects, no padding."""
    if not targets:
        return []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    results = []
    for page_num, page in enumerate(doc, 1):
        for target in targets:
            t = target.strip()
            if not t or len(t) < 2:
                continue
            for r in page.search_for(t, quads=False):
                results.append({
                    "page": page_num,
                    "rect": [r.x0, r.y0, r.x1, r.y1],
                    "matchedText": t,
                })
    # Deduplicate
    seen, out = set(), []
    for b in results:
        k = (b["page"], round(b["rect"][0], 1), round(b["rect"][1], 1))
        if k not in seen:
            seen.add(k)
            out.append(b)
    return out


def apply_redactions(pdf_bytes, boxes):
    """
    Black redaction boxes.
    Zero vertical padding — we use the exact rect from search_for.
    Only tiny horizontal padding (0.5pt) to cover antialiasing edges.
    This prevents ANY bleed into adjacent lines regardless of line spacing.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    for b in boxes:
        page = doc[b["page"] - 1]
        x0, y0, x1, y1 = b["rect"]
        # Only horizontal padding, NO vertical — prevents line bleed entirely
        r = fitz.Rect(x0 - 0.5, y0, x1 + 0.5, y1)
        page.add_redact_annot(r, fill=(0, 0, 0))

    for page in doc:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)

    return doc.tobytes()


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/logo")
def logo():
    return send_from_directory("static", "logo.png", mimetype="image/png")


@app.route("/detect", methods=["POST"])
def detect():
    try:
        f = request.files.get("file")
        if not f:
            return jsonify({"error": "No file uploaded"}), 400

        hint   = request.form.get("hint", "").strip()
        extras = [s.strip() for s in request.form.get("extras", "").splitlines() if s.strip()]
        mode   = request.form.get("mode", "ai")

        pdf_bytes = f.read()
        _session["pdf"]  = pdf_bytes
        _session["name"] = f.filename

        if mode == "manual":
            to_redact = []
            if hint:
                to_redact.append(hint)
            to_redact += extras
            to_redact = list(dict.fromkeys(to_redact))
            patient_name = hint or "Manual"
        else:
            text = extract_text(pdf_bytes)
            info = detect_pii(text, hint)
            to_redact = list(info.get("textToRedact") or [])
            if hint and hint not in to_redact:
                to_redact.insert(0, hint)
            to_redact = list(dict.fromkeys(to_redact + extras))
            patient_name = info.get("patientName", "Unknown")

        boxes = find_boxes(pdf_bytes, to_redact)
        return jsonify({
            "patientName": patient_name,
            "textToRedact": to_redact,
            "boxes": boxes,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/redact", methods=["POST"])
def redact():
    try:
        data      = request.get_json()
        pdf_bytes = _session.get("pdf")
        if not pdf_bytes:
            return jsonify({"error": "Session expired — please re-upload the PDF"}), 400
        redacted = apply_redactions(pdf_bytes, data.get("boxes", []))
        _session["redacted"]      = redacted
        _session["redacted_name"] = "REDACTED_" + _session.get("name", "doc.pdf")
        return jsonify({"filename": _session["redacted_name"]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/download")
def download():
    data = _session.get("redacted")
    name = _session.get("redacted_name", "redacted.pdf")
    if not data:
        return "Nothing to download", 404
    return send_file(BytesIO(data), as_attachment=True,
                     download_name=name, mimetype="application/pdf")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🔒 PDF Redaction Tool — 1621 Security Group")
    print(f"   http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
