import os
import re
import joblib
import pandas as pd
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(
    page_title="Medical Transcription Classifier",
    page_icon="🏥",
    layout="centered",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_nlp_tools():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    return set(stopwords.words("english")), WordNetLemmatizer()

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "best_model.pkl"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
    return model, vectorizer

stop_words, lemmatizer = load_nlp_tools()
model, vectorizer = load_artifacts()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    cleaned_tokens = [
        lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2
    ]
    return " ".join(cleaned_tokens)

SAMPLES = {
    "Select an example clinical note...": "",
    "Cardiovascular / Pulmonary": (
        "PREOPERATIVE DIAGNOSIS: Severe triple-vessel coronary artery disease. "
        "PROCEDURE: Coronary artery bypass grafting x3 using left internal mammary artery "
        "to the left anterior descending artery. Cardiopulmonary bypass was initiated."
    ),
    "Orthopedic": (
        "HISTORY: Patient slipped on ice and sustained a displaced distal radius fracture "
        "of the right wrist. Open reduction and internal fixation was performed using a volar locking plate."
    ),
    "Neurology": (
        "INDICATION: Recurrent migraine headaches and episodes of transient left-sided paresthesia. "
        "MRI of the brain without contrast shows no acute intracranial hemorrhage or mass effect."
    ),
    "Gastroenterology": (
        "PROCEDURE: Esophagogastroduodenoscopy (EGD) with biopsy. "
        "FINDINGS: Mild erythema in the gastric antrum consistent with gastritis. Duodenum appeared normal."
    ),
    "Radiology": (
        "EXAM: CT Chest without contrast. "
        "IMPRESSION: No focal pulmonary consolidation, pleural effusion, or pneumothorax. Mediastinal contours are unremarkable."
    ),
}

st.title("🏥 Medical Transcription Specialty Classifier")
st.markdown(
    "Paste a medical transcription or clinical note below to automatically classify it into its corresponding medical specialty."
)

selected_sample = st.selectbox("Quick-fill with a sample clinical note:", list(SAMPLES.keys()))
user_input = st.text_area(
    "Medical Transcription Text:",
    value=SAMPLES[selected_sample],
    height=200,
    placeholder="Enter clinical notes, operative reports, or radiology findings here...",
)

if st.button("Classify Transcription", type="primary"):
    if not user_input.strip():
        st.warning("Please enter some medical transcription text first.")
    else:
        cleaned = clean_text(user_input)
        if not cleaned:
            st.error("Input text contained no valid keywords after preprocessing.")
        else:
            vec_input = vectorizer.transform([cleaned])
            prediction = model.predict(vec_input)[0]
            probabilities = model.predict_proba(vec_input)[0]
            classes = model.classes_

            st.success(f"**Predicted Medical Specialty:** {prediction}")

            prob_df = pd.DataFrame({
                "Medical Specialty": classes,
                "Confidence (%)": (probabilities * 100).round(2),
            }).sort_values(by="Confidence (%)", ascending=False)

            st.subheader("Prediction Confidence Scores")
            st.bar_chart(prob_df.set_index("Medical Specialty"))
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Supported Specialties: Surgery, Cardiovascular / Pulmonary, Orthopedic, Radiology, Gastroenterology, Neurology."
)

stop_words, lemmatizer = load_nlp_tools()
model, vectorizer = load_artifacts()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    cleaned_tokens = [
        lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2
    ]
    return " ".join(cleaned_tokens)

SAMPLES = {
    "Select an example clinical note...": "",
    "Cardiovascular / Pulmonary": (
        "PREOPERATIVE DIAGNOSIS: Severe triple-vessel coronary artery disease. "
        "PROCEDURE: Coronary artery bypass grafting x3 using left internal mammary artery "
        "to the left anterior descending artery. Cardiopulmonary bypass was initiated."
    ),
    "Orthopedic": (
        "HISTORY: Patient slipped on ice and sustained a displaced distal radius fracture "
        "of the right wrist. Open reduction and internal fixation was performed using a volar locking plate."
    ),
    "Neurology": (
        "INDICATION: Recurrent migraine headaches and episodes of transient left-sided paresthesia. "
        "MRI of the brain without contrast shows no acute intracranial hemorrhage or mass effect."
    ),
    "Gastroenterology": (
        "PROCEDURE: Esophagogastroduodenoscopy (EGD) with biopsy. "
        "FINDINGS: Mild erythema in the gastric antrum consistent with gastritis. Duodenum appeared normal."
    ),
    "Radiology": (
        "EXAM: CT Chest without contrast. "
        "IMPRESSION: No focal pulmonary consolidation, pleural effusion, or pneumothorax. Mediastinal contours are unremarkable."
    ),
}

st.title("🏥 Medical Transcription Specialty Classifier")
st.markdown(
    "Paste a medical transcription or clinical note below to automatically classify it into its corresponding medical specialty."
)

selected_sample = st.selectbox("Quick-fill with a sample clinical note:", list(SAMPLES.keys()))
user_input = st.text_area(
    "Medical Transcription Text:",
    value=SAMPLES[selected_sample],
    height=200,
    placeholder="Enter clinical notes, operative reports, or radiology findings here...",
)

if st.button("Classify Transcription", type="primary"):
    if not user_input.strip():
        st.warning("Please enter some medical transcription text first.")
    else:
        cleaned = clean_text(user_input)
        if not cleaned:
            st.error("Input text contained no valid keywords after preprocessing.")
        else:
            vec_input = vectorizer.transform([cleaned])
            prediction = model.predict(vec_input)[0]
            probabilities = model.predict_proba(vec_input)[0]
            classes = model.classes_

            st.success(f"**Predicted Medical Specialty:** {prediction}")

            prob_df = pd.DataFrame({
                "Medical Specialty": classes,
                "Confidence (%)": (probabilities * 100).round(2),
            }).sort_values(by="Confidence (%)", ascending=False)

            st.subheader("Prediction Confidence Scores")
            st.bar_chart(prob_df.set_index("Medical Specialty"))
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Supported Specialties: Surgery, Cardiovascular / Pulmonary, Orthopedic, Radiology, Gastroenterology, Neurology."
)
