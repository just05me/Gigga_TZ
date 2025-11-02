"""
    Простой препроцессинг - импутация пропусков / кодирование категорий
"""

from typing import List
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """
        Создать готовый ColumnTransformer — универсальный предобработчик
    
        Числа: медианная импутация

        Категории: мода + OHE        
    """

    num = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    
    p = ColumnTransformer([("num", num, numeric_cols), ("cat", cat, categorical_cols)])
    
    return p