import pandas as pd

def load_reviews(nrows=5000):
    # Load dataset
    df = pd.read_csv("data/Reviews.csv",nrows=nrows)

    # Basic inspection
    print("Dataset Loaded Successfully ✅")
    print("Shape (rows, columns):", df.shape)
    print("\nColumn Names:")
    print(df.columns)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values per column:")
    print(df.isnull().sum())

    return df

if __name__ == "__main__":
    load_reviews()