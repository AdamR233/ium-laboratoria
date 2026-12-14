import os

import pandas as pd
from dotenv import load_dotenv
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

load_dotenv()
DATA_PATH = os.getenv("DATA_PATH")
TARGET = "target"


def download_data(path):
    # Zapisuje zbiór wine z scikit-learn do pliku CSV
    os.makedirs(os.path.dirname(path), exist_ok=True)
    load_wine(as_frame=True).frame.to_csv(path, index=False)


def load_data(path):
    return pd.read_csv(path)


def split_data(df, test_size, seed):
    if df.empty:
        raise ValueError("Zbiór danych jest pusty")
    if TARGET not in df.columns:
        raise ValueError(f"Brak kolumny {TARGET} w danych")

    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


if __name__ == "__main__":
    download_data(DATA_PATH)
    print(f"Dane zapisane do: {DATA_PATH}")
