import pandas as pd
import pytest
from sklearn.datasets import load_wine

from data_prep import load_data, split_data


@pytest.fixture
def df():
    return load_wine(as_frame=True).frame


def test_split_test_size(df):
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, seed=42)
    assert len(X_test) == pytest.approx(len(df) * 0.2, abs=1)


def test_split_sum_equals_whole(df):
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, seed=42)
    assert len(X_train) + len(X_test) == len(df)
    assert len(y_train) + len(y_test) == len(df)


def test_split_is_repeatable(df):
    first = split_data(df, test_size=0.2, seed=42)
    second = split_data(df, test_size=0.2, seed=42)
    assert first[1].index.equals(second[1].index)


def test_split_empty_data():
    with pytest.raises(ValueError):
        split_data(pd.DataFrame(), test_size=0.2, seed=42)


def test_split_without_target(df):
    with pytest.raises(ValueError):
        split_data(df.drop(columns="target"), test_size=0.2, seed=42)


def test_load_data_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("nie_ma_takiego_pliku.csv")
