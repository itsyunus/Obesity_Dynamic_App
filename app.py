
import streamlit as st
import pandas as pd, pickle, json, os, numpy as np

st.set_page_config(page_title="Obesity Prediction", layout="centered")

DATA_PATH = "ObesityDataSet.csv"
MODEL_PATH = "obesity_model.pkl"
ENC_PATH = "label_encoder.pkl"
FEATURES_PATH = "feature_names.pkl"
META_PATH = "feature_meta.json"

@st.cache_resource
def load_artifacts():
    artifacts = {}
    if os.path.exists(MODEL_PATH) and os.path.exists(ENC_PATH) and os.path.exists(FEATURES_PATH) and os.path.exists(META_PATH):
        artifacts['model'] = pickle.load(open(MODEL_PATH,'rb'))
        artifacts['encoders'] = pickle.load(open(ENC_PATH,'rb'))
        artifacts['feature_names'] = pickle.load(open(FEATURES_PATH,'rb'))
        artifacts['meta'] = json.load(open(META_PATH,'r'))
    else:
        artifacts = None
    return artifacts

st.title("🏥 Obesity Level Prediction (Dynamic Form)")
st.write("The app will use a saved model if available. Click **Retrain model** to train from dataset and refresh artifacts.")

art = load_artifacts()

col1, col2 = st.columns([1,1])
with col1:
    if st.button("Retrain model (train from ObesityDataSet.csv)"):
        st.info("Training. This may take a minute...")
        import subprocess, sys
        subprocess.run([sys.executable, "train_model.py"])
        st.rerun()
        
with col2:
    if st.button("Use existing model"):
        if not art:
            st.warning("No saved model artifacts found. Please Retrain model first.")
        else:
            st.success("Loaded saved model artifacts. Fill the form below.")

# Load artifacts after possible retrain
art = load_artifacts()

if not art:
    st.info("No model artifacts found. Please click 'Retrain model' to train and generate model files.")
    st.stop()

model = art['model']
encoders = art['encoders']
feature_names = art['feature_names']
meta = art['meta']

st.header("Input features")
input_vals = {}
for feat in feature_names:
    info = meta.get(feat, {})
    if info.get('type') == 'categorical':
        options = info.get('classes', [])
        # show selectbox with original options
        choice = st.selectbox(feat, options)
        input_vals[feat] = choice
    else:
        minv = info.get('min', 0)
        maxv = info.get('max', 100)
        meanv = info.get('mean', (minv+maxv)/2)
        val = st.number_input(feat, value=float(meanv), min_value=float(minv), max_value=float(maxv))
        input_vals[feat] = val

# Build DataFrame and encode
input_df = pd.DataFrame([input_vals])
for col, le in encoders.items():
    if col in input_df.columns:
        input_df[col] = le.transform(input_df[col].astype(str))

# Ensure columns order
input_df = input_df.reindex(columns=feature_names, fill_value=0)

if st.button("Predict Obesity Level"):
    pred = model.predict(input_df)[0]
    st.success(f"Predicted obesity level: **{pred}**")
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(input_df)
            top_idx = np.argmax(proba, axis=1)[0]
            st.info(f"Class probabilities: {dict(zip(model.classes_, proba[0].round(3)))}")
        except Exception:
            pass
