from flask import Flask, request, render_template
import joblib
import os
import sys

# --------------------------------------------------
# Add project root to Python path
# --------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.text_cleaner import clean_text

# --------------------------------------------------
# Flask app
# --------------------------------------------------
app = Flask(__name__)

# --------------------------------------------------
# Load model & vectorizer
# --------------------------------------------------
MODEL_PATH = os.path.join(PROJECT_ROOT, "src", "models", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(PROJECT_ROOT, "src", "models", "tfidf_vectorizer.pkl")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

sentiment_map = {
    0: "Negative 😞",
    1: "Neutral 😐",
    2: "Positive 😊"
}

# --------------------------------------------------
# Home page
# --------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")

# --------------------------------------------------
# Prediction route
# --------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    review = request.form["review"]

    cleaned = clean_text(review)
    vectorized = vectorizer.transform([cleaned])
    prediction = int(model.predict(vectorized)[0])

    return render_template(
        "index.html",
        review=review,
        sentiment=sentiment_map[prediction]
    )

# --------------------------------------------------
# Run app
# --------------------------------------------------
if __name__ == "__main__": 
   app.run(host="0.0.0.0", port=5000)
   