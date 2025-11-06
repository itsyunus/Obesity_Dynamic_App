
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import json, os

DATA_PATH = "ObesityDataSet.csv"

def train_and_save():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna()
    # detect target
    if 'NObeyesdad' in df.columns:
        target_col = 'NObeyesdad'
    elif 'ObesityLevel' in df.columns:
        target_col = 'ObesityLevel'
    else:
        # create from BMI if possible
        if {'Weight','Height'}.issubset(df.columns):
            df['BMI'] = df['Weight'] / ((df['Height'])**2)
            def bmi_label(b):
                if b < 18.5: return 'Underweight'
                elif b < 25: return 'Normal'
                elif b < 30: return 'Overweight'
                else: return 'Obese'
            df['ObesityLevel'] = df['BMI'].apply(bmi_label)
            target_col = 'ObesityLevel'
        else:
            raise ValueError("No target column and cannot create from BMI.")

    # prepare encoders and feature metadata
    label_encoders = {}
    feature_meta = {}
    X = df.drop(columns=[target_col])
    y = df[target_col]

    for col in X.columns:
        if X[col].dtype == 'object' or X[col].dtype.name=='category':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
            feature_meta[col] = {'type':'categorical', 'classes': le.classes_.tolist()}
        else:
            feature_meta[col] = {'type':'numeric', 'min': float(X[col].min()), 'max': float(X[col].max()), 'mean': float(X[col].mean())}

    # train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # model
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # save artifacts
    with open('obesity_model.pkl','wb') as f:
        pickle.dump(model,f)
    with open('label_encoder.pkl','wb') as f:
        pickle.dump(label_encoders,f)
    with open('feature_names.pkl','wb') as f:
        pickle.dump(list(X.columns),f)
    with open('feature_meta.json','w') as f:
        json.dump(feature_meta,f, indent=2)
    print("Saved: obesity_model.pkl, label_encoder.pkl, feature_names.pkl, feature_meta.json")

if __name__ == '__main__':
    train_and_save()
