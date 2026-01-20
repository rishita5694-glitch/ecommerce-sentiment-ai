import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix
import joblib

from src.data_loader.load_reviews import load_reviews
from src.preprocessing.text_cleaner import preprocess_dataframe
from src.preprocessing.label_creator import create_sentiment_labels


def train_sentiment_model():
    # 1️⃣ Load data
    df = load_reviews()

    # 2️⃣ Preprocess text
    df = preprocess_dataframe(df)

    # 3️⃣ Create labels
    df = create_sentiment_labels(df)

    # 4️⃣ Features & labels
    X = df["clean_text"]
    y = df["sentiment"]

    # 5️⃣ Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 6️⃣ TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 7️⃣ Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    # 8️⃣ Predictions
    y_pred = model.predict(X_test_tfidf)

    # 9️⃣ Evaluation
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    # Save model and vectorizer
    joblib.dump(model, "src/models/sentiment_model.pkl")
    joblib.dump(vectorizer, "src/models/tfidf_vectorizer.pkl")

    print("\nModel and vectorizer saved successfully!")


if __name__ == "__main__":
    train_sentiment_model()