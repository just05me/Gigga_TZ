"""
    Метрики и графики
    
    ROC-AUC
    
    precision
    
    recall
    
    f1 
    
    ROC-кривая
    
    матрица ошибок
"""

from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix, roc_curve
from typing import Dict, Any
import matplotlib.pyplot as plt
import numpy as np

def evaluate_binary(pipe, X_test, y_test, threshold=0.5) -> Dict[str, Any]:
    """
        Одной строкой получить полный набор метрик для бинарной классификации

        Это универсальная утилита, которая:

        Берём обученную модель в виде Pipeline
        Делает предсказания на тестовых данных
        Считает все ключевые метрики

        Возвращает удобный словарь для:

        Логирования

        Отчётов
        
        Визуализации
        
        Сравнения моделей
    """
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    roc_auc = roc_auc_score(y_test, y_proba)
    
    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)
    
    cm = confusion_matrix(y_test, y_pred)

    return {"roc_auc": float(roc_auc), "precision": float(p), "recall": float(r), "f1": float(f1), "confusion_matrix": cm}

def plot_confusion_matrix(cm, title: str = "Confusion Matrix"):
    """
        Нарисовать информативную матрицу ошибок - Cofusion Matrix

        Цветовой картой

        Числами внутри ячеек
        
        Подписями осей
        
        Цветом текста
        
        Цветовой шкалой
    """

    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    
    ticks = np.arange(2)
    
    plt.xticks(ticks, ["Pred 0", "Pred 1"])
    plt.yticks(ticks, ["True 0", "True 1"])
    
    th = cm.max()/2.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i,j]), ha="center", va="center",
                     color="white" if cm[i,j]>th else "black")
            
    plt.tight_layout(); plt.ylabel("True label"); plt.xlabel("Predicted label"); plt.show()

def plot_roc(pipe, X_test, y_test, label: str = "Model"):
    """
        Нарисовать ROC - Receiver Operating Characteristic

        Как хорошо модель разделяет классы
        
        Как меняется баланс между TPR и FPR при изменении порога
        
        AUC
    """

    fpr, tpr, _ = roc_curve(y_test, pipe.predict_proba(X_test)[:,1])
    
    plt.figure()
    plt.plot(fpr, tpr, label=label)
    plt.plot([0,1],[0,1],"--")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curve"); plt.legend(loc="lower right"); plt.show()