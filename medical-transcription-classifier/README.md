# Multiclass Medical Transcription Classification

An end-to-end NLP system that classifies clinical transcriptions into 6 medical specialties (`Surgery`, `Cardiovascular / Pulmonary`, `Orthopedic`, `Radiology`, `Gastroenterology`, and `Neurology`) using TF-IDF vectorization and supervised machine learning.

## Dataset
- **Source:** [Kaggle Medical Transcriptions (mtsamples.csv)](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions)
- **Input Feature:** `transcription`
- **Target Variable:** `medical_specialty`

## Project Files
- `app.py`: Streamlit web application for real-time classification and confidence scoring.
- `Medical_Transcription_Classification.ipynb`: Complete data exploration, preprocessing, model comparison, and evaluation notebook.
- `best_model.pkl` & `tfidf_vectorizer.pkl`: Serialized trained classifier and TF-IDF vectorizer.
- `confusion_matrix.png` & `class_distribution.png`: Evaluation and dataset visualizations.
