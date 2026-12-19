
import os

import re

import sqlite3

from datetime import datetime, timedelta

import pandas as pd

import streamlit as st

import torch

from PIL import Image

from transformers import (

    DonutProcessor,

    VisionEncoderDecoderModel,

    AutoTokenizer,

    AutoModelForTokenClassification,

    pipeline,

)

# ============================================================

# PrescripAI Phase 4 - Enhanced UI

# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

NER_MODEL_PATH = os.path.join(

    PROJECT_DIR, "artifacts", "prescripai-ner-final"

)

OCR_MODEL_NAME = "chinmays18/medical-prescription-ocr"

DB_PATH = os.path.join(

    PROJECT_DIR, "medication_history.db"

)

DEVICE = (

    "mps"

    if torch.backends.mps.is_available()

    else "cuda"

    if torch.cuda.is_available()

    else "cpu"

)

TARGET_FIELDS = [

    "MEDICINE",

    "DOSAGE",

    "FREQUENCY",

    "DURATION",

    "INSTRUCTION",

]



# ============================================================

# UI

# ============================================================

st.set_page_config(

    page_title="PrescripAI",

    page_icon="💊",

    layout="wide",

)

st.markdown(

    """

    <style>

    :root {

        --ink: #173b3b;

        --muted: #668080;

        --line: #dce9e6;

        --paper: #f6faf8;

        --mint: #dff2ec;

        --coral: #e9785d;

    }

    .stApp {

        background: linear-gradient(180deg, #f5faf8 0%, #ffffff 38%);

    }

    .block-container {

        max-width: 1180px;

        padding-top: 4rem;

        padding-bottom: 4rem;

    }

    .hero {

        color: var(--ink);

        font-family: Georgia, serif;

        font-size: 3rem;

        font-weight: 700;

        letter-spacing: 0;

        margin-bottom: 0;

    }

    .subtitle {

        color: var(--muted);

        font-size: 1.05rem;

        margin: .2rem 0 1.5rem;

    }

    .eyebrow {

        color: var(--coral);

        font-size: .74rem;

        font-weight: 800;

        letter-spacing: .14em;

        line-height: 1.3;

        text-transform: uppercase;

        margin-bottom: .35rem;

    }

    .section-kicker {

        color: var(--coral);

        font-size: .72rem;

        font-weight: 800;

        letter-spacing: .12em;

        text-transform: uppercase;

        margin: 1.3rem 0 .25rem;

    }

    .section-lead {

        color: var(--muted);

        font-size: .95rem;

        margin-bottom: 1rem;

    }

    .metric-card {

        background: rgba(255,255,255,.76);

        border: 1px solid var(--line);

        border-radius: 10px;

        min-height: 120px;

        padding: 1rem;

    }

    div[data-testid="stMetric"] {

        background: rgba(255,255,255,.76);

        border: 1px solid var(--line);

        border-radius: 10px;

        padding: .85rem 1rem;

    }

    div[data-testid="stMetricLabel"] {

        color: var(--muted);

    }

    div[data-testid="stMetricValue"] {

        color: var(--ink);

    }

    .stButton > button[kind="primary"] {

        background: var(--ink);

        border-color: var(--ink);

        min-height: 3rem;

    }

    .stButton > button[kind="primary"]\:hover {

        background: #285b59;

        border-color: #285b59;

    }

    [data-testid="stFileUploader"] {

        background: rgba(255,255,255,.66);

        border: 1px dashed #9fc6bd;

        border-radius: 10px;

        padding: .35rem;

    }

    .stTabs [data-baseweb="tab-list"] {

        gap: 1.5rem;

        border-bottom: 1px solid var(--line);

    }

    .stTabs [data-baseweb="tab"] {

        color: var(--muted);

        padding-left: .1rem;

        padding-right: .1rem;

    }

    .stTabs [aria-selected="true"] {

        color: var(--ink);

    }

    div[data-testid="stDataFrame"] {

        border: 1px solid var(--line);

        border-radius: 10px;

        overflow: hidden;

    }

    </style>

    """,

    unsafe_allow_html=True,

)

st.markdown(

    '<div class="eyebrow">Prescription intelligence workspace</div>',

    unsafe_allow_html=True,

)

st.markdown(

    '<div class="hero">💊 PrescripAI</div>',

    unsafe_allow_html=True,

)

st.markdown(

    '<div class="subtitle">'

    'Prescription Intelligence & Personal Medication History'

    '</div>',

    unsafe_allow_html=True,

)

st.info(

    "Research prototype only. PrescripAI extracts and organizes "

    "prescription information. It does not diagnose, prescribe, "

    "change medication doses, or replace a doctor/pharmacist."

)



# ============================================================

# DATABASE

# ============================================================

def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn



def init_db():

    conn = get_connection()

    cur = conn.cursor()

    cur.execute(

        """

        CREATE TABLE IF NOT EXISTS medication_history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            created_at TEXT NOT NULL,

            prescription_date TEXT,

            source_file TEXT,

            medicine TEXT,

            dosage TEXT,

            frequency TEXT,

            duration TEXT,

            instruction TEXT,

            raw_text TEXT

        )

        """

    )
    cur.execute(

        """
        CREATE TABLE IF NOT EXISTS medication_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id INTEGER NOT NULL,
            taken_at TEXT NOT NULL,
            note TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (record_id)
                REFERENCES medication_history(id)
                ON DELETE CASCADE
        )
        """

    )

    # Simple migration for databases created by the earlier Phase 4 app.

    columns = {

        row[1]

        for row in cur.execute(

            "PRAGMA table_info(medication_history)"

        ).fetchall()

    }

    if "prescription_date" not in columns:

        cur.execute(

            "ALTER TABLE medication_history "

            "ADD COLUMN prescription_date TEXT"

        )

    conn.commit()

    conn.close()


def add_taken_log(record_id, taken_at, note=""):

    conn = get_connection()
    cursor = conn.execute(
        """
        INSERT INTO medication_events (
            record_id,
            taken_at,
            note,
            created_at
        )
        SELECT ?, ?, ?, ?
        WHERE EXISTS (
            SELECT 1 FROM medication_history WHERE id = ?
        )
        """,
        (
            record_id,
            taken_at,
            note.strip() or None,
            datetime.now().astimezone().isoformat(timespec="seconds"),
            record_id,
        ),
    )
    if cursor.rowcount != 1:
        conn.close()
        raise ValueError("The selected medication record no longer exists.")
    conn.commit()
    conn.close()


def load_taken_logs():

    conn = get_connection()
    logs = pd.read_sql_query(
        """
        SELECT
            e.id,
            e.taken_at,
            h.medicine,
            h.dosage,
            e.note
        FROM medication_events AS e
        JOIN medication_history AS h
            ON h.id = e.record_id
        ORDER BY e.taken_at DESC, e.id DESC
        """,
        conn,
    )
    conn.close()
    return logs


def add_record(

    source_file,

    prescription_date,

    medicine,

    dosage,

    frequency,

    duration,

    instruction,

    raw_text,

):

    conn = get_connection()

    conn.execute(

        """

        INSERT INTO medication_history (

            created_at,

            prescription_date,

            source_file,

            medicine,

            dosage,

            frequency,

            duration,

            instruction,

            raw_text

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

        """,

        (

            datetime.now().isoformat(timespec="seconds"),

            prescription_date,

            source_file,

            medicine,

            dosage,

            frequency,

            duration,

            instruction,

            raw_text,

        ),

    )

    conn.commit()

    conn.close()



def load_history(search=""):

    conn = get_connection()

    sql = """

        SELECT

            id,

            prescription_date,

            created_at,

            source_file,

            medicine,

            dosage,

            frequency,

            duration,

            instruction,

            raw_text

        FROM medication_history

    """

    params = []

    if search:

        sql += """

            WHERE

                medicine LIKE ?

                OR dosage LIKE ?

                OR frequency LIKE ?

                OR duration LIKE ?

                OR instruction LIKE ?

        """

        p = f"%{search}%"

        params = [p, p, p, p, p]

    sql += """

        ORDER BY

            COALESCE(prescription_date, substr(created_at,1,10)) DESC,

            id DESC

    """

    df = pd.read_sql_query(

        sql,

        conn,

        params=params,

    )

    conn.close()

    return df



# ============================================================

# MODEL LOADING

# ============================================================

@st.cache_resource

def load_ner():

    if not os.path.isdir(NER_MODEL_PATH):

        raise FileNotFoundError(

            "\nFinal NER model not found.\n\n"

            f"Expected location:\n{NER_MODEL_PATH}\n\n"

            "Copy the 'artifacts/prescripai-ner-final' "

            "folder from the Phase 3 project into the Phase 4 project."

        )

    tokenizer = AutoTokenizer.from_pretrained(

        NER_MODEL_PATH

    )

    model = AutoModelForTokenClassification.from_pretrained(

        NER_MODEL_PATH

    )

    model.to(DEVICE)

    model.eval()

    return pipeline(

        "token-classification",

        model=model,

        tokenizer=tokenizer,

        aggregation_strategy="simple",

        device=-1,

    )



@st.cache_resource

def load_ocr():

    processor = DonutProcessor.from_pretrained(

        OCR_MODEL_NAME

    )

    model = VisionEncoderDecoderModel.from_pretrained(

        OCR_MODEL_NAME

    )

    model.to(DEVICE)

    model.eval()

    return processor, model



# ============================================================

# OCR

# ============================================================

def clean_text(text):

    text = text.replace("<s_ocr>", " ")

    text = text.replace("</s>", " ")

    return re.sub(r"\s+", " ", text).strip()



def run_ocr(image):

    processor, model = load_ocr()

    pixel_values = processor(

        images=image,

        return_tensors="pt",

    ).pixel_values.to(DEVICE)

    decoder_input_ids = (

        processor.tokenizer(

            "<s_ocr>",

            add_special_tokens=False,

            return_tensors="pt",

        ).input_ids.to(DEVICE)

    )

    with torch.no_grad():

        generated_ids = model.generate(

            pixel_values,

            decoder_input_ids=decoder_input_ids,

            max_length=512,

            num_beams=1,

            early_stopping=True,

        )

    return clean_text(

        processor.batch_decode(

            generated_ids,

            skip_special_tokens=True,

        )[0]

    )



# ============================================================

# TRANSFORMER + LIGHT POST-PROCESSING

# ============================================================

def raw_transformer_entities(text):

    ner = load_ner()

    cleaned = clean_text(text)

    predictions = ner(cleaned)

    result = {

        field: []

        for field in TARGET_FIELDS

    }

    for p in predictions:

        label = p["entity_group"]

        if label not in result:

            continue

        value = (

            p["word"]

            .replace("##", "")

            .strip()

        )

        if value:

            result[label].append(value)

    return result



def rule_patterns(text):

    cleaned = clean_text(text)

    dosage = re.findall(

        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|mL)\b",

        cleaned,

        flags=re.IGNORECASE,

    )

    frequency = re.findall(

        r"\b(?\:every\s+\d+\s+(?\:hours?|days?)|"

        r"once\s+daily|"

        r"twice\s+daily|"

        r"three\s+times\s+daily|"

        r"four\s+times\s+daily|"

        r"\d+\s+times\s+daily|"

        r"daily|weekly)\b",

        cleaned,

        flags=re.IGNORECASE,

    )

    duration = re.findall(

        r"\bfor\s+\d+\s+(?\:days?|weeks?|months?)\b",

        cleaned,

        flags=re.IGNORECASE,

    )

    return dosage, frequency, duration



def hybrid_extract(text):

    """

    Transformer-first extraction with lightweight deterministic

    corrections for obvious dosage/frequency/duration patterns.

    """

    result = raw_transformer_entities(text)

    dosage, frequency, duration = rule_patterns(text)

    if dosage:

        result["DOSAGE"] = dosage

    if frequency:

        result["FREQUENCY"] = frequency

    if duration:

        result["DURATION"] = duration

    return result



# ============================================================

# PRESCRIPTION DATE EXTRACTION

# ============================================================

def extract_date(text):

    patterns = [

        r"\b(20\d{2}[-/]\d{1,2}[-/]\d{1,2})\b",

        r"\b(\d{1,2}[-/]\d{1,2}[-/]\(?:20)?\d{2})\b",

    ]

    for pattern in patterns:

        m = re.search(pattern, text)

        if m:

            return m.group(1)

    return ""



# ============================================================

# MEDICATION INSIGHTS

# ============================================================

def duration_to_days(duration):

    if not duration:

        return None

    match = re.search(

        r"(\d+)\s*(day|days|week|weeks|month|months)",

        str(duration),

        flags=re.IGNORECASE,

    )

    if not match:

        return None

    value = int(match.group(1))

    unit = match.group(2).lower()

    if unit.startswith("day"):

        return value

    if unit.startswith("week"):

        return value * 7

    if unit.startswith("month"):

        return value * 30

    return None



def get_insights(df):

    insights = []

    suggestions = []

    predictions = []

    if df.empty:

        return insights, suggestions, predictions

    medicines = (

        df["medicine"]

        .fillna("")

        .str.strip()

    )

    non_empty = medicines[medicines != ""]

    # Repeated medicines

    counts = (

        non_empty

        .str.lower()

        .value_counts()

    )

    for med, count in counts.items():

        if count >= 2:

            display_name = med.title()

            insights.append(

                f"{display_name} appears in {count} medication records."

            )

            suggestions.append(

                f"Review previous {display_name} entries when comparing "

                "future prescriptions."

            )

    # Total records

    insights.append(

        f"{len(df)} medication records are currently stored."

    )

    # Recent record

    if not df.empty:

        recent = df.iloc[0]

        if recent["medicine"]:

            insights.append(

                f"Most recent recorded medicine: "

                f"{recent['medicine']}."

            )

    # Course-end estimates

    today = datetime.now().date()

    for _, row in df.iterrows():

        duration_text = (

            row["duration"]

            or row["raw_text"]

        )

        duration_days = duration_to_days(

            duration_text

        )

        date_text = row["prescription_date"]

        date_source = "prescription date"

        if not date_text and row["raw_text"]:

            date_text = extract_date(

                str(row["raw_text"])

            )

            date_source = "prescription text"

        if not date_text and row["created_at"]:

            date_text = str(row["created_at"])[:10]

            date_source = "recorded date"

        if not duration_days or not date_text:

            continue

        parsed = None

        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):

            try:

                parsed = datetime.strptime(

                    str(date_text),

                    fmt,

                ).date()

                break

            except ValueError:

                continue

        if not parsed:

            continue

        end_date = (

            parsed

            + timedelta(days=duration_days)

        )

        predictions.append(

            {

                "medicine": row["medicine"],

                "end_date": end_date.isoformat(),

                "days_remaining": (

                    end_date - today

                ).days,

                "date_source": date_source,

            }

        )

    # Missing information suggestions

    missing_duration = sum(

        duration_to_days(

            row["duration"]

            or row["raw_text"]

        ) is None

        for _, row in df.iterrows()

    )

    if missing_duration:

        suggestions.append(

            f"{missing_duration} stored record(s) do not contain "

            "a detected duration. Verify the original prescription."

        )

    missing_medicine = (

        df["medicine"]

        .fillna("")

        .astype(str)

        .str.strip()

        .eq("")

        .sum()

    )

    if missing_medicine:

        suggestions.append(

            "Some records are missing a medicine name. "

            "Verify extracted information before relying on the history."

        )

    if not suggestions:

        suggestions.append(

            "No obvious data-quality suggestions were detected."

        )

    return insights, suggestions, predictions




def get_extraction_quality(result, ocr_text):

    detected_fields = sum(

        bool(result.get(field))

        for field in TARGET_FIELDS

    )

    coverage = round(

        detected_fields / len(TARGET_FIELDS) * 100

    )

    flags = []

    if not result.get("MEDICINE"):

        flags.append("Medicine name was not detected.")

    if not result.get("DOSAGE"):

        flags.append("Dosage was not detected.")

    if not result.get("DURATION"):

        flags.append("Duration was not detected.")

    if len(ocr_text.split()) < 8:

        flags.append("OCR text is very short; check the image quality.")

    return coverage, flags



# ============================================================

# RULE BASELINE FOR MODEL COMPARISON

# ============================================================

def baseline_extract(text):

    cleaned = clean_text(text)

    medicine_vocabulary = [

        "amoxicillin",

        "ibuprofen",

        "prednisone",

        "metformin",

        "omeprazole",

        "amlodipine",

        "atorvastatin",

        "losartan",

        "lisinopril",

        "gabapentin",

        "paracetamol",

        "azithromycin",

        "montelukast",

        "pantoprazole",

        "domperidone",

    ]

    result = {

        "MEDICINE": [],

        "DOSAGE": [],

        "FREQUENCY": [],

        "DURATION": [],

    }

    for med in medicine_vocabulary:

        if re.search(

            rf"\b{re.escape(med)}\b",

            cleaned,

            flags=re.IGNORECASE,

        ):

            result["MEDICINE"].append(med)

    dosage, frequency, duration = rule_patterns(

        cleaned

    )

    result["DOSAGE"] = dosage

    result["FREQUENCY"] = frequency

    result["DURATION"] = duration

    return result



# ============================================================

# APP

# ============================================================

init_db()

tabs = st.tabs(

    [

        "📄 Process Prescription",

        "📊 Medication Dashboard",

        "📚 Medication History",

        "🔬 Model Comparison",

        "🕒 Dose Log",

    ]
)

# ------------------------------------------------------------

# TAB 1

# ------------------------------------------------------------

with tabs[0]:

    st.markdown(

        '<div class="section-kicker">01 · Intake</div>',

        unsafe_allow_html=True,

    )

    st.header("Turn a prescription into a record")

    st.markdown(

        '<div class="section-lead">Upload a clear prescription image, '

        'review the extracted fields, then save a verified snapshot to your history.</div>',

        unsafe_allow_html=True,

    )

    uploaded = st.file_uploader(

        "Drop a prescription image here",

        type=["png", "jpg", "jpeg"],

        help="PNG or JPG files work best. Handwritten prescriptions may need review.",

    )

    if uploaded:

        image = Image.open(

            uploaded

        ).convert("RGB")

        c1, c2 = st.columns([1.05, 1], gap="large")

        with c1:

            st.caption("SOURCE IMAGE")

            st.image(

                image,

                caption="Uploaded prescription",

                width="stretch",

            )

        with c2:

            st.caption("EXTRACTION ENGINE")

            st.markdown(

                "**OCR → Transformer NER**  \n"

                "Converts the image into medicine, dosage, frequency, duration, and instruction fields."

            )

            if st.button(

                "Extract Medication Information",

                type="primary",

            ):
                if not os.path.isdir(NER_MODEL_PATH):
                    st.error(
                        "The local NER model is missing, so extraction cannot "
                        "continue. Add the trained model at "
                        f"`{NER_MODEL_PATH}` and try again."
                    )
                else:
                    with st.spinner(
                        "Running OCR..."
                    ):
                        ocr_text = run_ocr(image)

                    with st.spinner(
                        "Running PrescripAI..."
                    ):
                        transformer_result = raw_transformer_entities(
                            ocr_text
                        )
                        final_result = hybrid_extract(
                            ocr_text
                        )

                    st.session_state["ocr_text"] = ocr_text
                    st.session_state["transformer_result"] = transformer_result
                    st.session_state["final_result"] = final_result
                    st.session_state["source_file"] = uploaded.name

                    for field in TARGET_FIELDS:
                        st.session_state[f"verified_{field}"] = ", ".join(
                            final_result.get(field, [])
                        )

    if "ocr_text" in st.session_state:

        st.markdown(

            '<div class="section-kicker">02 · Review</div>',

            unsafe_allow_html=True,

        )

        st.subheader("What PrescripAI found")

        st.text_area(

            "Extracted prescription text",

            st.session_state["ocr_text"],

            height=160,

        )

        st.caption("Detected fields can be reviewed before they are added to your personal history.")

        result = st.session_state[

            "final_result"

        ]

        coverage, quality_flags = get_extraction_quality(

            result,

            st.session_state["ocr_text"],

        )

        status = (

            "Review recommended"

            if quality_flags

            else "Ready to verify"

        )

        metric_a, metric_b = st.columns(2)

        metric_a.metric(

            "Field Detection Coverage",

            f"{coverage}%",

        )

        metric_b.metric(

            "Review status",

            status,

        )

        if quality_flags:

            st.warning(

                "Review the highlighted fields before saving: "

                + " ".join(quality_flags)

            )

        cols = st.columns(5)

        for col, field in zip(

            cols,

            TARGET_FIELDS,

        ):

            with col:

                st.text_input(

                    field.title(),

                    key=f"verified_{field}",

                    placeholder="Not detected",

                )

        st.caption(

            "These fields are editable so you can correct OCR or NER errors "

            "before creating a history record."

        )

        prescription_date = extract_date(

            st.session_state["ocr_text"]

        )

        st.markdown(

            '<div class="section-kicker">03 · Save</div>',

            unsafe_allow_html=True,

        )

        st.subheader("Add this record to history")

        date_value = st.text_input(

            "Prescription date (optional)",

            value=prescription_date,

            help="Used for timeline and course-end estimates.",

        )

        if st.button(

            "Save Medication Record",

            type="primary",

        ):

            save_result = st.session_state[

                "final_result"

            ]

            add_record(

                st.session_state[

                    "source_file"

                ],

                date_value,

                st.session_state[

                    "verified_MEDICINE"

                ],

                st.session_state[

                    "verified_DOSAGE"

                ],

                st.session_state[

                    "verified_FREQUENCY"

                ],

                st.session_state[

                    "verified_DURATION"

                ],

                st.session_state[

                    "verified_INSTRUCTION"

                ],

                st.session_state[

                    "ocr_text"

                ],

            )

            st.success(

                "Medication record saved successfully."

            )

# ------------------------------------------------------------

# TAB 2

# ------------------------------------------------------------

with tabs[1]:

    st.markdown(

        '<div class="section-kicker">Medication overview</div>',

        unsafe_allow_html=True,

    )

    st.header("Medication intelligence")

    st.markdown(

        '<div class="section-lead">A quiet summary of what has been recorded, repeated, and estimated from your history.</div>',

        unsafe_allow_html=True,

    )

    history = load_history()

    if history.empty:

        st.info(

            "Save at least one prescription record "

            "to see insights and predictions."

        )

    else:

        insights, suggestions, predictions = (

            get_insights(history)

        )

        # Metrics

        unique_medicines = (

            history["medicine"]

            .fillna("")

            .str.lower()

            .str.strip()

        )

        unique_medicines = (

            unique_medicines[

                unique_medicines != ""

            ].nunique()

        )

        repeated = 0

        counts = (

            history["medicine"]

            .fillna("")

            .str.lower()

            .str.strip()

            .value_counts()

        )

        repeated = int(

            (counts >= 2).sum()

        )

        review_columns = [

            "medicine",

            "dosage",

            "frequency",

            "duration",

        ]

        complete_records = history[review_columns].fillna("").apply(

            lambda row: all(

                str(value).strip()

                for value in row

            ),

            axis=1,

        ).sum()

        records_needing_review = len(history) - complete_records

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric(

            "Medication Records",

            len(history),

        )

        c2.metric(

            "Unique Medicines",

            unique_medicines,

        )

        c3.metric(

            "Recurring Medicines",

            repeated,

        )

        c4.metric(

            "Course Estimates",

            len(predictions),

        )

        c5.metric(

            "Needs Review",

            records_needing_review,

        )

        st.divider()

        # Insights

        st.subheader("💡 Learnings / Insights")

        for item in insights:

            st.write(f"• {item}")

        st.divider()

        # Predictions

        st.subheader("📅 Medication Course Estimates")

        if predictions:

            pred_df = pd.DataFrame(

                predictions

            )

            for _, row in pred_df.iterrows():

                days = int(

                    row["days_remaining"]

                )

                if days > 0:

                    message = (

                        f"**{row['medicine']}** is "

                        f"estimated to complete on "

                        f"**{row['end_date']}** "

                        f"({days} day(s) remaining)."

                    )

                elif days == 0:

                    message = (

                        f"**{row['medicine']}** is "

                        "estimated to complete today."

                    )

                else:

                    message = (

                        f"**{row['medicine']}** has a "

                        f"course-end estimate of "

                        f"{row['end_date']} based on "

                        f"the {row['date_source']} and "

                        "detected course duration."

                    )

                st.write(

                    f"• {message}"

                )

                st.caption(

                    "Estimate based on the "

                    f"{row['date_source']} and detected course duration."

                )

        else:

            st.info(

                "No course-end estimates are available yet. Save a record "

                "with a detected duration, such as ‘for 7 days’, to see "

                "an estimated completion date here."

            )

        st.divider()

        # Suggestions

        st.subheader("💬 Suggestions")

        for item in suggestions:

            st.write(f"• {item}")

        st.divider()


        st.divider()

        # Medicine-specific history
        st.subheader("🔎 Medicine History")

        available_medicines = sorted(
            {
                str(value).strip()
                for value in history["medicine"].fillna("")
                if str(value).strip()
            }
        )

        if available_medicines:
            selected_medicine = st.selectbox(
                "Select a medicine to review its history",
                ["Select a medicine"] + available_medicines,
            )

            if selected_medicine != "Select a medicine":
                medicine_history = history[
                    history["medicine"].fillna("").str.strip().str.lower()
                    == selected_medicine.strip().lower()
                ][
                    [
                        "prescription_date",
                        "medicine",
                        "dosage",
                        "frequency",
                        "duration",
                        "instruction",
                    ]
                ].copy()

                st.dataframe(
                    medicine_history,
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.caption("No named medicines are available yet.")

        st.divider()

        # Timeline
        st.subheader("🗓 Medication Timeline")

        timeline = history[

            [

                "prescription_date",

                "medicine",

                "dosage",

                "frequency",

                "duration",

            ]

        ].copy()

        timeline["prescription_date"] = pd.to_datetime(

            timeline["prescription_date"],

            errors="coerce",

        )

        timeline = timeline.sort_values(

            "prescription_date"

        )

        st.dataframe(

            timeline,

            width="stretch",

            hide_index=True,

        )

        st.caption(

            "Insights and predictions above are derived only from "

            "stored prescription-history data; they are not medical recommendations."

        )

# ------------------------------------------------------------

# TAB 3

# ------------------------------------------------------------

with tabs[2]:

    st.markdown(

        '<div class="section-kicker">Your records</div>',

        unsafe_allow_html=True,

    )

    st.header("Medication history")

    search = st.text_input(

        "Search your saved records",

        placeholder="Search by medicine, dosage, frequency, or instruction",

    )

    history = load_history(

        search

    )

    if history.empty:

        st.info(

            "No medication records found."

        )

    else:

        st.download_button(

            "Download history as CSV",

            history.to_csv(index=False).encode("utf-8"),

            file_name="prescripai_medication_history.csv",

            mime="text/csv",

        )

        st.caption(

            f"{len(history)} saved record(s)"

            + (f" matching “{search}”." if search else ".")

        )

        display = history[

            [

                "prescription_date",

                "medicine",

                "dosage",

                "frequency",

                "duration",

                "instruction",

            ]

        ]

        st.dataframe(

            display,

            width="stretch",

            hide_index=True,

        )

        st.subheader(

            "Record Details"

        )

        for _, row in history.iterrows():

            label = (

                row["medicine"]

                or "Medication Record"

            )

            with st.expander(

                f"{label} — "

                f"{row['prescription_date'] or row['created_at']}"

            ):

                st.write(

                    f"**Dosage:** {row['dosage'] or '—'}"

                )

                st.write(

                    f"**Frequency:** {row['frequency'] or '—'}"

                )

                st.write(

                    f"**Duration:** {row['duration'] or '—'}"

                )

                st.write(

                    f"**Instruction:** {row['instruction'] or '—'}"

                )

# ------------------------------------------------------------

# TAB 4

# ------------------------------------------------------------

with tabs[3]:

    st.markdown(

        '<div class="section-kicker">Method check</div>',

        unsafe_allow_html=True,

    )

    st.header("Compare extraction methods")

    st.markdown(

        '<div class="section-lead">See where the deterministic baseline and Transformer model identify different information.</div>',

        unsafe_allow_html=True,

    )

    comparison_text = st.text_area(

        "Enter prescription text",

        value=(

            "Medications: Amoxicillin 500 mg - "

            "Take twice daily for 7 days after meals"

        ),

        height=130,

    )

    if st.button(

        "Compare Models"

    ):

        rule_result = baseline_extract(

            comparison_text

        )

        transformer_result = (

            raw_transformer_entities(

                comparison_text

            )

        )

        c1, c2 = st.columns(2)

        with c1:

            st.subheader(

                "Rule-Based Baseline"

            )

            for field, values in (

                rule_result.items()

            ):

                st.markdown(

                    f"**{field.title()}**"

                )

                if values:

                    for v in values:

                        st.write(

                            f"• {v}"

                        )

                else:

                    st.caption(

                        "Not detected"

                    )

        with c2:

            st.subheader(

                "PrescripAI Transformer"

            )

            for field in TARGET_FIELDS:

                st.markdown(

                    f"**{field.title()}**"

                )

                values = transformer_result.get(

                    field,

                    [],

                )

                if values:

                    for v in values:

                        st.write(

                            f"• {v}"

                        )

                else:

                    st.caption(

                        "Not detected"

                    )

st.caption(

    "PrescripAI is an academic research prototype for "

    "information extraction and medication-history organization."

)

# ------------------------------------------------------------
# TAB 5 — USER-CONFIRMED DOSE LOG
# ------------------------------------------------------------

with tabs[4]:

    st.markdown(
        '<div class="section-kicker">Personal medication tracking</div>',
        unsafe_allow_html=True,
    )
    st.header("Dose log")
    st.markdown(
        '<div class="section-lead">Record a dose only after you confirm it was taken.</div>',
        unsafe_allow_html=True,
    )
    st.info(
        "This log records your entries only. It does not create a dosing "
        "schedule, send reminders, detect missed doses, or assess adherence."
    )

    history_for_logging = load_history()
    trackable_records = history_for_logging[
        history_for_logging["medicine"].fillna("").str.strip() != ""
    ]

    if trackable_records.empty:
        st.info(
            "Save a reviewed prescription with a medicine name before logging a dose."
        )
    else:
        record_options = trackable_records.to_dict("records")

        def record_label(record):
            date_label = record["prescription_date"] or "undated record"
            dosage_label = record["dosage"] or "dosage not recorded"
            return (
                f"{record['medicine']} · {dosage_label} · "
                f"{date_label} · record #{record['id']}"
            )

        with st.form("dose_log_form"):
            selected_record = st.selectbox(
                "Medication record",
                record_options,
                format_func=record_label,
            )
            taken_date = st.date_input(
                "Date taken",
                value=datetime.now().date(),
            )
            taken_time = st.time_input(
                "Time taken",
                value=datetime.now().time().replace(second=0, microsecond=0),
            )
            note = st.text_input(
                "Optional note",
                placeholder="For your own record",
            )
            confirmed = st.checkbox(
                "I confirm I took this medicine at the selected date and time."
            )
            submitted = st.form_submit_button(
                "Record dose as taken",
                type="primary",
                disabled=not confirmed,
            )

        if submitted:
            taken_at = datetime.combine(
                taken_date,
                taken_time,
            ).astimezone().isoformat(timespec="minutes")
            add_taken_log(
                selected_record["id"],
                taken_at,
                note,
            )
            st.success("Dose recorded.")
            st.rerun()

    dose_logs = load_taken_logs()
    st.subheader("Recently recorded doses")
    if dose_logs.empty:
        st.caption("No doses have been logged yet.")
    else:
        dose_logs["taken_at"] = pd.to_datetime(
            dose_logs["taken_at"],
            errors="coerce",
        )
        logged_today = int(
            (dose_logs["taken_at"].dt.date == datetime.now().date()).sum()
        )
        metric_1, metric_2 = st.columns(2)
        metric_1.metric("User-confirmed entries", len(dose_logs))
        metric_2.metric("Logged today", logged_today)

        display_logs = dose_logs[
            ["taken_at", "medicine", "dosage", "note"]
        ].copy()
        display_logs["taken_at"] = display_logs["taken_at"].dt.strftime(
            "%Y-%m-%d %I:%M %p"
        )
        display_logs = display_logs.rename(
            columns={
                "taken_at": "Taken at",
                "medicine": "Medicine",
                "dosage": "Recorded dosage",
                "note": "Note",
            }
        )
        st.dataframe(
            display_logs,
            width="stretch",
            hide_index=True,
        )