# PDF Redaction Tool

Removes patient identifiers from NHS medical letters. Upload a PDF, AI detects the name/DOB/NHS number/address, black boxes are drawn permanently over them, download the result.

**Stack:** Python · Flask · PyMuPDF · NVIDIA NIM (Llama 3.3 70B)

---

## Run locally

```bash
pip install -r requirements.txt
export NVIDIA_API_KEY=your_nvapi_key_here
python app.py
```

Open `http://localhost:5000`

---

## Deploy to Render (free)

1. Fork this repo
2. Go to [render.com](https://render.com) → New → Web Service → connect your fork
3. Set environment variable: `NVIDIA_API_KEY = your_key`
4. Deploy — Render auto-detects the `Procfile`

---

## How it works

1. PDF text is extracted with PyMuPDF
2. Text is sent to Llama 3.3 70B via NVIDIA NIM to identify PII
3. PyMuPDF places redaction annotations over matched text and applies them (removes underlying data, not just painted over)
4. Redacted PDF is returned for download
