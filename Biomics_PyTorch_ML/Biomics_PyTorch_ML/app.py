import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pickle
import torch
import torch.nn as nn
import pandas as pd

from flask import Flask, request, render_template


app = Flask(__name__)


class BreastCancerModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 2)
        )

    def forward(self, x):
        return self.network(x)


model = BreastCancerModel()
model.load_state_dict(torch.load("breast_cancer_model.pth"))
model.eval()

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    uploaded_file = request.files["file"]

    if uploaded_file.filename == "":
        return render_template("index.html", error="Please upload a CSV file.")

    df = pd.read_csv(uploaded_file)

    missing_columns = [col for col in feature_names if col not in df.columns]

    if missing_columns:
        return render_template(
            "index.html",
            error=f"Missing columns: {', '.join(missing_columns)}"
        )

    X = df[feature_names]
    X_scaled = scaler.transform(X)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():
        outputs = model(X_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predictions = torch.argmax(probabilities, dim=1)

    df["prediction"] = predictions.numpy()
    df["prediction_label"] = df["prediction"].map({
        0: "malignant",
        1: "benign"
    })
    df["probability_malignant"] = probabilities[:, 0].numpy()
    df["probability_benign"] = probabilities[:, 1].numpy()

    results = df.to_dict(orient="records")

    return render_template("index.html", results=results)


if __name__ == "__main__":
    app.run(debug=True)