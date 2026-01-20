import pandas as pd
from src.data_loader.load_reviews import load_reviews
from src.preprocessing.text_cleaner import preprocess_dataframe


def create_sentiment_labels(df):
    """
    Converts Amazon review scores into sentiment labels
    """
    def map_score(score):
        if score >= 4:
            return 2   # pos
        elif score == 3:
            return 1   # Neutral
        else:
            return 0  # negative

    df = df.copy()
    df["sentiment"] = df["Score"].apply(map_score)
    return df


if __name__ == "__main__":
    df = load_reviews(nrows=5000)
    df = preprocess_dataframe(df)
    df = create_sentiment_labels(df)

    print("Sentiment label distribution:")
    print(df["sentiment"].value_counts())

    print("\nSample rows:")
    print(df[["Score", "sentiment", "clean_text"]].head())