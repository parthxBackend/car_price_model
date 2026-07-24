import os
import pandas as pd
import joblib
from flask import Flask, request, jsonify
import sklearn.compose._column_transformer

# --- FIX FOR VERSION MISMATCH ---
if not hasattr(sklearn.compose._column_transformer, '_RemainderColsList'):
    class _RemainderColsList:
        pass
    sklearn.compose._column_transformer._RemainderColsList = _RemainderColsList
# --------------------------------

# Initialize Flask
app = Flask(__name__)

# Load model files
print("Loading model files...")

rf_model = joblib.load("random_forest_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")
feature_names = joblib.load("feature_names.pkl")

print("Model loaded successfully!")

# Prediction API
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        input_data = pd.DataFrame([data])

        processed_data = preprocessor.transform(input_data)

        if hasattr(processed_data, "toarray"):
            processed_data = processed_data.toarray()

        processed_df = pd.DataFrame(processed_data, columns=feature_names)

        prediction = rf_model.predict(processed_df)

        return jsonify({
            "success": True,
            "predicted_price": float(round(prediction[0], 2))
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


@app.route("/")
def home():
    return "Car Price Prediction API is Running!"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)