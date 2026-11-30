# Лабораторная работа 2

Модель цены аренды квартиры (вариант 33)


Задача регрессии: по характеристикам объявления предсказать месячную стоимость аренды `rent_rub` (₽).
Метрики качества: R², MAE, RMSE (считаются на отложенной валидационной выборке).
Дедлайн сдачи: 30 ноября 23:59.

## Установка окружения

Требуется Python >= 3.13.

- через uv (рекомендуется): `uv sync` — зависимости зафиксированы в `uv.lock`;
- или через pip: `pip install -r requirements.txt` (файл экспортирован из uv: `uv export`).

## Запуск

1. Положить `rent_v33.csv` и `data_description_v33.md` в `data/raw/`.
2. `jupyter notebook` — выполнить ноутбуки строго по порядку, сверху вниз:
   - `notebooks/01_preparation.ipynb` — определение формата, аудит, очистка (дубли, пустой таргет), сплит train/val/test → `data/interim/` в исходном виде;
   - `notebooks/02_feature_engineering.ipynb` — EDA по train, очистка и признаки внутри sklearn `Pipeline` (fit только на train) → `data/processed/`, `models/preprocessing_pipeline.joblib`;
   - `notebooks/03_modeling.ipynb` — baseline + модели, таблица метрик на валидации, лучшая модель → `models/best_model.joblib`.
3. Инференс на тестовых данных (например, на отложенной test-выборке):

   ```bash
   python inference.py --input data/interim/rent_v33_test.csv --output predictions.csv
   ```

   Скрипт загружает полный Pipeline из `models/best_model.joblib` и сохраняет предсказания `rent_rub_pred` (+ `listing_id`, если он есть во входном файле).

## Структура репозитория

```
├── README.md                  этот файл
├── requirements.txt           зависимости (экспорт из uv)
├── pyproject.toml / uv.lock   то же окружение через uv
├── inference.py               предсказание на тестовых данных
├── TASK.md                    условие лабораторной
├── notebooks/                 01_preparation, 02_feature_engineering, 03_modeling
├── modules/                   config, load_data, splitting, transformers, pipeline
├── models/                    .joblib-артефакты (preprocessing_pipeline, best_model)
└── data/                      raw/ interim/ processed/ — не в гите (.gitignore)
```

## Ограничения задания

- Нельзя ансамбли (`sklearn.ensemble`, xgboost, lightgbm, catboost) и AutoML — только линейные модели, kNN, одиночное дерево.
- Весь препроцессинг — внутри `Pipeline` / `ColumnTransformer`; все статистики считаются только на train.
- `random_state` фиксирован (`modules/config.py`, RANDOM_STATE = 42); гиперпараметры подбираются только на train.
- Лучшая модель обязательна в `models/` целиком (препроцессинг + модель) в формате `.joblib`.

## Результат

Лучшая модель — **Ridge (α под CV) поверх polynomial(deg=2) числовых признаков с log1p таргетом**, сохранена целиком (препроцессинг + log-обёртка + модель) в `models/best_model.joblib`.
Подробно: `notebooks/03_modeling.ipynb` — 5-fold CV на train + метрики на val для всех моделей, feature selection (SelectKBest), интерпретация (коэффициенты, permutation importance, SHAP).

Метрики (валидация, 2 429 строк; полная таблица — `models/metrics_val.csv`):

## Использование ИИ-ассистента

ИИ-ассистент использовался для scaffolding репозитория (структура, `.gitignore`, `README`, `inference.py`), рефакторинга модулей (`modules/`) и черновиков ноутбуков моделирования (CV, подбор моделей, интерпретация). Сами проверяли: чистый прогон ноутбуков 01→03 сверху вниз без ошибок