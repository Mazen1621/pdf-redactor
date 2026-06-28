import os, json, re
import fitz
from flask import Flask, request, jsonify, send_file, send_from_directory
from openai import OpenAI
from io import BytesIO

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL    = "meta/llama-3.3-70b-instruct"

app = Flask(__name__, static_folder="static")
_session = {}

def get_client():
    key = os.environ.get("NVIDIA_API_KEY", "")
    if not key:
        raise ValueError("NVIDIA_API_KEY environment variable not set")
    return OpenAI(api_key=key, base_url=NVIDIA_BASE_URL)

def extract_text(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    out = ""
    for i, page in enumerate(doc):
        out += f"--- PAGE {i+1} ---\n{page.get_text()}\n\n"
    return out

def detect_pii(text, hint=""):
    system = (
        "You are a medical document redaction assistant. "
        "Return ONLY raw JSON — no markdown, no explanation. Start with { end with }.\n\n"
        'Format: {"patientName":"NAME","textToRedact":["string1","string2"]}\n\n'
        "Include in textToRedact:\n"
        "- Patient full name as shown (e.g. EMYR RHYS ANSLOW)\n"
        "- Name with DoB bracket if present (e.g. EMYR RHYS ANSLOW[DoB:13-Mar-2009])\n"
        "- Date of birth in every format shown\n"
        "- NHS number in every format shown (e.g. 701 182 4421 and 701-182-4421)\n"
        "- Each address line separately\n"
        "- Salutation name (e.g. Mr. Anslow)\n"
        "DO NOT include: hospital names, doctor names, appointment dates, medical terms."
    )
    user = (f"Patient name hint: {hint}\n\n" if hint else "") + f"PDF text:\n{text[:12000]}"
    client = get_client()
    resp = client.chat.completions.create(
        model=NVIDIA_MODEL,
        messages=[{"role":"system","content":system},{"role":"user","content":user}],
        max_tokens=800, temperature=0.1,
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
    if not targets: return []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    norm = lambda s: " ".join(s.lower().split())
    results = []
    for page_num, page in enumerate(doc, 1):
        words = page.get_text("words")
        for orig in targets:
            if not orig or len(orig.strip()) < 2: continue
            for r in page.search_for(orig):
                results.append({"page":page_num,"rect":[r.x0,r.y0,r.x1,r.y1],"matchedText":orig})
            nt = norm(orig)
            for w in words:
                wn = norm(w[4])
                if len(wn) < 2: continue
                if wn in nt or nt in wn or any(p in wn for p in nt.split() if len(p)>3):
                    results.append({"page":page_num,"rect":[w[0],w[1],w[2],w[3]],"matchedText":w[4]})
    seen, out = set(), []
    for b in results:
        k = (b["page"], round(b["rect"][0]), round(b["rect"][1]))
        if k not in seen: seen.add(k); out.append(b)
    return out

def apply_redactions(pdf_bytes, boxes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    for b in boxes:
        doc[b["page"]-1].add_redact_annot(fitz.Rect(b["rect"]), fill=(0,0,0))
    for page in doc:
        page.apply_redactions()
    return doc.tobytes()

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/detect", methods=["POST"])
def detect():
    try:
        f = request.files.get("file")
        if not f: return jsonify({"error":"No file"}), 400
        hint   = request.form.get("hint","")
        extras = [s.strip() for s in request.form.get("extras","").splitlines() if s.strip()]
        # Allow API key override from the UI (for when env var isn't set)
        ui_key = request.form.get("apiKey","").strip()
        if ui_key:
            os.environ["NVIDIA_API_KEY"] = ui_key

        pdf_bytes = f.read()
        _session["pdf"]  = pdf_bytes
        _session["name"] = f.filename

        text = extract_text(pdf_bytes)
        info = detect_pii(text, hint)

        to_redact = list(info.get("textToRedact") or [])
        if hint and hint not in to_redact: to_redact.insert(0, hint)
        to_redact = list(dict.fromkeys(to_redact + extras))
        boxes = find_boxes(pdf_bytes, to_redact)
        return jsonify({"patientName":info.get("patientName","Unknown"),
                        "textToRedact":to_redact,"boxes":boxes})
    except Exception as e:
        return jsonify({"error":str(e)}), 500

@app.route("/redact", methods=["POST"])
def redact():
    try:
        data = request.get_json()
        pdf_bytes = _session.get("pdf")
        if not pdf_bytes: return jsonify({"error":"Session expired — re-upload the PDF"}), 400
        redacted = apply_redactions(pdf_bytes, data.get("boxes",[]))
        _session["redacted"] = redacted
        _session["redacted_name"] = "REDACTED_" + _session.get("name","doc.pdf")
        return jsonify({"filename":_session["redacted_name"]})
    except Exception as e:
        return jsonify({"error":str(e)}), 500

@app.route("/download")
def download():
    data = _session.get("redacted")
    name = _session.get("redacted_name","redacted.pdf")
    if not data: return "Nothing to download", 404
    return send_file(BytesIO(data), as_attachment=True,
                     download_name=name, mimetype="application/pdf")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🔒 PDF Redaction Tool — http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
