import joblib
import numpy as np

model = joblib.load("models/loan_model.pkl")
scaler = joblib.load("models/scaler.pkl")

def predict_loan(data):
    data = np.array(data).reshape(1, -1)
    data = scaler.transform(data)

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    return prediction, probability