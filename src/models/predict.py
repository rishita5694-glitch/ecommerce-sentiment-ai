import joblib
import re

# ---------------------------
# Text cleaning (same as training)
# ---------------------------
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text


# ---------------------------
# Load model and vectorizer
# ---------------------------
MODEL_PATH = "src/models/sentiment_model.pkl"
VECTORIZER_PATH = "src/models/tfidf_vectorizer.pkl"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


# ---------------------------
# Predict function
# ---------------------------
def predict_sentiment(text):
    cleaned_text = clean_text(text)
    vectorized_text = vectorizer.transform([cleaned_text])
    prediction = model.predict(vectorized_text)[0]

    if prediction == 2:
        return "Positive 😊"
    elif prediction == 1:
        return "Neutral 😐"
    else:
        return "Negative 😞"


# ---------------------------
# Run from terminal
# ---------------------------
if __name__ == "__main__":
    print("\nSentiment Prediction System")
    print("-" * 30)

    while True:
        user_input = input("\nEnter a review (or type 'exit'): ")

        if user_input.lower() == "exit":
            print("Exiting...")
            break

        result = predict_sentiment(user_input)
        print("Predicted Sentiment:", result)