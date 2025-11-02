"""
    LogisticRegression и RandomForest
    
    Cравнение по ROC-AUC + сохранение лучшего пайплайна
"""

from .data import load_data, split_xy, train_test_split_stratified, feature_types
from .models import make_logreg, make_random_forest
from .preprocessing import build_preprocessor
from .metrics import evaluate_binary

from sklearn.model_selection import StratifiedKFold, cross_val_score
from joblib import dump
import argparse, json

def main(data_path: str, out_path: str):
    # Данные
    df = load_data(data_path)
    X, y = split_xy(df)

    X_train, X_test, y_train, y_test = train_test_split_stratified(X, y)

    # Препроцессинг
    num, cat = feature_types(X)
    pre = build_preprocessor(num, cat)

    # Модели
    LogisticRegression = make_logreg(pre)
    RandomForest = make_random_forest(pre)

    # Кросс валидация по ROC-AUC - train
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    LogisticRegression_cv = cross_val_score(LogisticRegression, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
    RandomForest_cv = cross_val_score(RandomForest, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()

    # Обучаем обе модели на train и меряем - test
    LogisticRegression.fit(X_train, y_train)
    LogisticRegression_m = evaluate_binary(LogisticRegression, X_test, y_test)

    RandomForest.fit(X_train, y_train)
    RandomForest_m = evaluate_binary(RandomForest, X_test, y_test)

    # Выбираем лучшую по ROC-AUC - тесте и сохраняем
    best = RandomForest if RandomForest_m["roc_auc"] >= LogisticRegression_m["roc_auc"] else LogisticRegression
    dump(best, out_path)

    print(json.dumps({
        "cv_auc": {"LogReg": LogisticRegression_cv, "RandomForest": RandomForest_cv},
        "test_lr": LogisticRegression_m,
        "test_rf": RandomForest_m,
        "best": "RandomForest" if best is RandomForest else "LogisticRegression",
        "saved_to": out_path
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--data_path", required=True)
    p.add_argument("--out", default="artifacts/model_pipeline.joblib")
    
    a = p.parse_args()
    
    main(a.data_path, a.out)