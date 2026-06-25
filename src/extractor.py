import os
import pdfplumber
import pandas as pd

def extract_from_folder(folder_path: str) -> pd.DataFrame:
    records = []
    for fname in os.listdir(folder_path):
        if not fname.lower().endswith(".pdf"):
            continue

        name = os.path.splitext(fname)[0]

        # Extract category from filenames such as:
        # Business_Report_01.pdf
        # Legal_01.pdf
        # Medical_01.pdf
        # Research_01.pdf
        category = "_".join(name.split("_")[:-1])

        text = _read_pdf(os.path.join(folder_path, fname))

        records.append({
            "filename": fname,
            "category": category,
            "text": text
        })
    return pd.DataFrame(records)

def _read_pdf(path: str) -> str:
    try:
        with pdfplumber.open(path) as pdf:
            text = " ".join(
                page.extract_text() or ""
                for page in pdf.pages
            )

            if not text.strip():
                print(f"[extractor] Empty PDF: {path}")

            return text

    except Exception as e:
        print(f"[extractor] Failed: {path} — {e}")
        return ""