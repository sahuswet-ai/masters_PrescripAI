# PrescripAI

PrescripAI is a research prototype exploring how AI could help people organize
prescription information and personal medication records.

The current app is a Streamlit demonstration that extracts text from a
prescription image, identifies medication-related fields, and lets a user save
and search records locally. The broader product idea is to bring prescriptions,
medication tracking, pharmacy spending, and understandable medicine information
together in one place.

## What works in this prototype

- Upload a prescription image and run OCR with the Donut-based
  `chinmays18/medical-prescription-ocr` model.
- Extract medicine, dosage, frequency, duration, and instruction fields with a
  locally supplied token-classification model.
- Review extracted information and save records to a local SQLite database.
- Search saved medication history and compare rule-based and transformer
  extraction.
- Manually log a dose as taken against a saved medication record, then review
  recent entries. Each entry requires explicit user confirmation.

## Ideas for future development

These are planned directions, not features currently implemented:

- Optional reminders based on a user-entered schedule.
- Opt-in extraction of pharmacy, date, and amount from receipts or messages.
- Plain-language medicine information from a photograph of packaging or a
  label.
- A cautious comparison of a photographed medicine with a saved prescription,
  flagging differences for review by a pharmacist or doctor.

## Run locally

Use Python 3.9 or newer. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app's OCR model is downloaded from Hugging Face when first needed. The NER
model is not included in this repository; place the trained model directory at
`artifacts/prescripai-ner-final` before using NER. Model weights and generated
local medication history are intentionally excluded from Git.

## Safety and privacy

This is an educational research prototype, not a medical device. It does not
diagnose conditions, recommend medicines or doses, verify that a medicine is
safe, or replace a clinician or pharmacist. AI extraction can be wrong; review
all details with a qualified professional before relying on them.

The dose log records only entries a user explicitly confirms. It does not infer
whether a dose was due or missed, calculate adherence, or send reminders.

Do not use real patient information in demos or commit personal health data.
The app writes prescription history and dose logs to the local
`medication_history.db`, which is ignored by Git. The OCR model is fetched from
Hugging Face; review the model's terms and privacy implications before using
the app with sensitive information.

## Technology

- Python, Streamlit
- PyTorch and Hugging Face Transformers
- Donut prescription OCR and token-classification NER
- SQLite for local medication history
