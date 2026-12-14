import os
import pickle

from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import load_data, split_data

load_dotenv()
DATA_PATH = os.getenv("DATA_PATH")
MODEL_PATH = os.getenv("MODEL_PATH")
RESULTS_PATH = os.getenv("RESULTS_PATH")
TEST_SIZE = float(os.getenv("TEST_SIZE"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED"))


if __name__ == "__main__":
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    # Ten sam podział co w train.py, więc zbiór testowy jest identyczny
    df = load_data(DATA_PATH)
    _, X_test, _, y_test = split_data(df, TEST_SIZE, RANDOM_SEED)

    y_pred = model.predict(X_test)
    results = (
        f"Model: {MODEL_PATH}\n"
        f"Liczba próbek testowych: {len(y_test)}\n"
        f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n\n"
        f"{classification_report(y_test, y_pred, digits=4)}"
    )

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write(results)

    print(results)
    print(f"Wyniki zapisane do: {RESULTS_PATH}")
