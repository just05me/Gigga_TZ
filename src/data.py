"""
    Обработка данных

    Импорт экспорт

    Разделение по классам
"""

from sklearn.model_selection import train_test_split
from typing import Tuple, List
import pandas as pd

TARGET_COL = "ушел_из_банка"


def load_data(path: str) -> pd.DataFrame:
    """
        Чекает есть ли в DataFrame нужная нам column

        Возвращает DataFrame
    """

    df = pd.read_csv(path, sep=',', encoding='utf-8')
    assert TARGET_COL in df.columns, f"Missing target column: {TARGET_COL}"

    return df

def split_xy(df: pd.DataFrame):
    """
        Делим данные на X / y

        X - Берет в себя все кроме целевого столбца

        у - Берет в себя только целевой столбец переведенный в INT
    """

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    return X, y

def train_test_split_stratified(X, y, test_size=0.2, random_state=21):
    """
        Делит данные на Test / Trein и сохраняет пропорции классов
    """

    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def feature_types(X) -> Tuple[List[str], List[str]]:
    """
        Возвращает кортеж из двух List[str]

        1. Numeric столбцы
        2. Categorical столбцы
    """

    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]

    return numeric, categorical