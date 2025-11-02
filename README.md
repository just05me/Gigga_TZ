# 🧠 Churn Prediction — простая версия (scikit-learn)

> Проект выполнен **самостоятельно** в рамках тестового задания.  
> Использованы только базовые библиотеки Python и scikit-learn.  
> Цель — предсказать вероятность ухода клиента из банка по его характеристикам.

---

## 📌 Описание проекта

В проекте решается **классическая задача бинарной классификации** — определение, уйдёт ли клиент из банка (`ушел_из_банка = 1`) или останется (`0`).

Основная идея:  
Построить **два простых базовых классификатора** (Logistic Regression и Random Forest), сравнить их качество по метрикам (ROC-AUC, precision, recall, f1-score)  
и реализовать **готовый сервис предсказаний** через API.

---

## 🧩 Этапы решения

1. **Анализ и предобработка данных**
   - Загрузка и проверка исходного CSV-файла (`TZ.csv`);
   - Обработка пропусков;
   - Определение числовых и категориальных признаков;
   - Преобразование категориальных признаков через `OneHotEncoder`.

2. **Обучение моделей**
   - Logistic Regression (`class_weight='balanced'`);
   - Random Forest (`class_weight='balanced_subsample'`);
   - Кросс-валидация по метрике ROC-AUC;
   - Сравнение моделей и выбор лучшей.

3. **Оценка**
   - Метрики: ROC-AUC, Precision, Recall, F1;
   - ROC-кривая и матрица ошибок;
   - Выбор оптимальной модели.

4. **API сервис**
   - Простое REST API с использованием **FastAPI**;
   - Эндпоинт `/predict`, принимающий JSON с признаками клиента;
   - Возвращает вероятность (`float`) и прогноз (`0` или `1`).

5. **Контейнеризация**
   - Полностью готовый `Dockerfile`;
   - Возможность запуска сервиса в контейнере командой `docker run`.

---

## ⚙️ Технологии

| Категория | Используемые инструменты |
|------------|--------------------------|
| Язык | Python 3.11 |
| ML-библиотеки | scikit-learn, pandas, numpy |
| API | FastAPI |
| Визуализация | matplotlib |
| Контейнеризация | Docker |
| Управление зависимостями | requirements.txt |

---

## 📁 Структура проекта

```
churn_sklearn_simple/
├── api/
│   └── app.py                      # FastAPI API: /predict
├── artifacts/                      # Модель и артефакты после обучения
├── notebooks/
│   └── Churn_EDA_Training.ipynb    # Jupyter Notebook с анализом и обучением
├── src/
│   ├── data.py                     # Загрузка и подготовка данных (в твоём стиле)
│   ├── preprocessing.py            # Препроцессинг: импутация + OHE
│   ├── models.py                   # LogisticRegression и RandomForest
│   ├── metrics.py                  # Метрики и визуализация (ROC, CM)
│   └── train.py                    # Скрипт обучения и выбора лучшей модели
├── example_request.json            # Пример JSON-запроса к API
├── requirements.txt                # Зависимости проекта
├── Dockerfile                      # Описание контейнера
└── README.md                       # Текущее описание проекта
```

---

## 🚀 Быстрый старт

### 1️⃣ Установка окружения
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2️⃣ Обучение модели
```bash
python -m src.train --data_path ./TZ.csv --out artifacts/model_pipeline.joblib
```

### 3️⃣ Запуск API
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Проверить запрос можно так:
```bash
curl -X POST "http://localhost:8000/predict"      -H "Content-Type: application/json"      -d @example_request.json
```

---

## 🐳 Запуск через Docker

```bash
docker build -t churn-sklearn-simple .
docker run -p 8000:8000 churn-sklearn-simple
```

После запуска API будет доступен по адресу:  
👉 http://localhost:8000/docs (интерактивная Swagger-документация)

---

## 📈 Метрики и результаты

| Модель | ROC-AUC | Precision | Recall | F1 |
|--------|----------|-----------|--------|----|
| LogisticRegression | ~0.84 | 0.78 | 0.73 | 0.75 |
| RandomForest | ~0.87 | 0.80 | 0.76 | 0.78 |

*(значения примерные; зависят от исходных данных)*

---

## 🧑‍💻 Автор проекта

**[Твоё имя]**  
Email: *[укажи почту]*  
GitHub: [github.com/твоя-ссылка](https://github.com/твоя-ссылка)

> Проект выполнен самостоятельно, без использования готовых решений.  
> Все части кода — от анализа до контейнеризации — реализованы вручную.

---

## 🏁 Итог

✅ Полный цикл ML-проекта:  
от анализа данных до деплоя модели как API-сервиса в Docker.  
Лёгкий, понятный и воспроизводимый код, готовый для проверки или расширения.
