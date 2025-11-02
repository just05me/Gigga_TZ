"""
    Две простые модели: LogisticRegression и RandomForest
"""

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def make_logreg(pre):
    """
        Классический классификатор
        
        class_weight='balanced' -  если случай дисбаланса
    """

    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs"))])

def make_random_forest(pre):
    """
    Небольшой рандомный лес
    
    Тоже с весами под дисбаланс
    """

    return Pipeline([("pre", pre),
                     ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                    class_weight="balanced_subsample", random_state=42))])