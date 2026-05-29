import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import os

CSV_PATH = os.path.join(os.path.dirname(__file__), 'data',
                        'vibration_fault_classification_random_forest.csv')

def train_and_predict():
    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=['label'])

    feature_cols = [c for c in df.columns
                    if c not in ('path', 'label') and df[c].dtype != object]

    X = df[feature_cols].fillna(0)
    y = df['label']

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    df['predicted_label'] = le.inverse_transform(model.predict(X))

    def to_condition(label):
        if label == 'normal_like': return 'Good'
        elif label in ('misalignment_like','bearing_like'): return 'Danger'
        return 'OK'

    df['condition'] = df['predicted_label'].apply(to_condition)
    df['timestamp'] = df['path']
    df['segment_id'] = ['TRK-' + str(i+1).zfill(4) for i in range(len(df))]
    df['fault_type'] = df['predicted_label'].str.replace('_like','').str.replace('_',' ').str.title()

    return df[['segment_id','timestamp','fault_type','condition','predicted_label']], round(acc*100, 2)
