import re
import pandas as pd


def clean_text(text):
    """
    Basic and FAST text cleaning.
    No NLTK. Safe for large datasets.
    """
    if not isinstance(text, str):
        return ""

    # lowercase
    text = text.lower()

    # remove numbers and special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataframe(df):
    """
    Applies text cleaning to the Text column
    and creates a clean_text column.
    """
    df = df.copy()

    if "Text" not in df.columns:
        raise ValueError("Column 'Text' not found in dataframe")

    df["clean_text"] = df["Text"].apply(clean_text)

    return df


# 🔹 Run this file directly to test preprocessing
if __name__ == "__main__":
    from src.data_loader.load_reviews import load_reviews

    print("Loading data...")
    df = load_reviews(nrows=5000)  # IMPORTANT: limit rows

    print("Preprocessing text...")
    df = preprocess_dataframe(df)

    print("\nSample cleaned text:")
    print(df[["Text", "clean_text"]].head())