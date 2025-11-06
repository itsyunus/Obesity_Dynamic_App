# Obesity Prediction Dynamic App

## What is included
- train_model.py         # trains RandomForest and saves artifacts
- app.py                 # Streamlit app that builds dynamic form matching trained model
- ObesityDataSet.csv     # dataset (you provided)
- requirements.txt

## How to use
1. Install dependencies:
   pip install -r requirements.txt

2. Run app (first time, click "Retrain model" to train and save model artifacts):
   streamlit run app.py

Artifacts saved by training:
- obesity_model.pkl
- label_encoder.pkl
- feature_names.pkl
- feature_meta.json
