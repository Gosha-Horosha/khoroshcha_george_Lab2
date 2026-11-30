"""Кастомные sklearn-трансформеры для предобработки данных.

Все трансформеры обучаются только на train (внутри Pipeline),
чтобы на валидации и тесте не было утечки статистик.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from modules import config

# латинские буквы, которые встречаются в русских названиях районов

_LATIN_TO_CYRILLIC = str.maketrans(
    {"c": "с", "C": "с", "e": "е", "E": "е", "o": "о", "O": "о",
     "p": "р", "P": "р", "a": "а", "A": "а", "x": "х", "X": "х",
     "y": "у", "Y": "у", "k": "к", "K": "к", "m": "м", "M": "м",
     "t": "т", "T": "т", "h": "н", "H": "н", "b": "в", "B": "в"}
)


class DataFrameTransformerMixin:
    """Запоминает имена колонок и возвращает их в get_feature_names_out.

    Для трансформеров, которые не меняют набор колонок, достаточно вызвать
    set_columns_ в fit; трансформеры, добавляющие колонки, переопределяют
    get_feature_names_out.
    """

    def set_columns_(self, X):
        self.feature_names_in_ = list(X.columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return list(getattr(self, "feature_names_in_", input_features))


def normalize_district(value) -> str | float:
    """Канонизирует одно название района.

    Этапы: нижний регистр -> замена латинских омоглифов -> удаление
    служебных суффиксов («р-н», «мкр.», «район») -> справочник опечаток.
    """
    if not isinstance(value, str):
        return np.nan
    s = value.strip().lower().replace("ё", "е").translate(_LATIN_TO_CYRILLIC)
    for suffix in (" район", " р-н", " мкр.", " мкр", " рн"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    return config.DISTRICT_ALIASES.get(s, s)


class DistrictNormalizer(DataFrameTransformerMixin, BaseEstimator, TransformerMixin):
    """Канонизирует названия районов (регистр, пробелы, омоглифы, опечатки).

    На входе — DataFrame; заменяет колонку district на канонические имена.
    Неизвестные районы остаются как есть (после базовой нормализации) —
    OneHotEncoder с handle_unknown='ignore' обработает их на инференсе.
    """

    def fit(self, X, y=None):
        return self.set_columns_(X)

    def transform(self, X):
        X = X.copy()
        X["district"] = X["district"].map(normalize_district)
        return X


class YesNoEncoder(DataFrameTransformerMixin, BaseEstimator, TransformerMixin):
    """Переводит колонки вида «Да/Нет» в 1/0 (регистр не важен).
    Всё, что не распознано как «Да», «Нет» или NaN, становится NaN.
    """

    def __init__(self, columns=None):
        self.columns = columns if columns is not None else config.YES_NO_COLUMNS

    def fit(self, X, y=None):
        return self.set_columns_(X)

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            s = X[col].astype("string").str.strip().str.lower()
            X[col] = s.map({"да": 1.0, "нет": 0.0}).astype("float64")
        return X


class MetroMissingCleaner(DataFrameTransformerMixin, BaseEstimator, TransformerMixin):
    """Заменяет заглушка 99999 (маркер отсутствия данных) в metro_distance_m на NaN и добавляет флаг has_metro.
    В сырых данных 99999 означает «метро поблизости нет» (около 29% строк),
    это не реальное расстояние.
    """

    def __init__(self, no_data_value=config.METRO_NO_DATA_VALUE, distance_col="metro_distance_m",
                 flag_col="has_metro"):
        self.no_data_value = no_data_value
        self.distance_col = distance_col
        self.flag_col = flag_col

    def fit(self, X, y=None):
        return self.set_columns_(X)

    def get_feature_names_out(self, input_features=None):
        names = list(getattr(self, "feature_names_in_", input_features))
        return names + [self.flag_col] if self.flag_col not in names else names

    def transform(self, X):
        X = X.copy()
        dist = pd.to_numeric(X[self.distance_col], errors="coerce")
        X[self.flag_col] = ((dist != self.no_data_value) & dist.notna()).astype("float64")
        X[self.distance_col] = dist.where(dist != self.no_data_value)
        return X


class LogicFixer(DataFrameTransformerMixin, BaseEstimator, TransformerMixin):
    """Чинит логические противоречия между колонками.

    - floors_total < floor  -> floors_total := floor (этаж не может быть
      выше этажности дома);
    - living_area > total_area -> living_area := NaN (площадь не может
      превышать общую, imputer заполнит на следующем шаге).
    """

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self.set_columns_(X)

    def transform(self, X):
        X = X.copy()
        floors = pd.to_numeric(X["floors_total"], errors="coerce")
        floor = pd.to_numeric(X["floor"], errors="coerce")
        X["floors_total"] = floors.where(floors >= floor, floor)

        total = pd.to_numeric(X["total_area"], errors="coerce")
        living = pd.to_numeric(X["living_area"], errors="coerce")
        X["living_area"] = living.where(living <= total)
        return X


class DomainOutlierCleaner(DataFrameTransformerMixin, BaseEstimator, TransformerMixin):
    """Убирает значения, невозможные физически (границы заданы доменно, не по данным).

    - distance_to_center_km больше DISTANCE_TO_CENTER_MAX_KM -> NaN
      (в файле все такие значения — от 3400 до 15600 «км»);
    - ceiling_height вне [CEILING_HEIGHT_MIN, CEILING_HEIGHT_MAX] -> NaN.
    """

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self.set_columns_(X)

    def transform(self, X):
        X = X.copy()
        dist = pd.to_numeric(X["distance_to_center_km"], errors="coerce")
        X["distance_to_center_km"] = dist.where(dist <= config.DISTANCE_TO_CENTER_MAX_KM)

        ch = pd.to_numeric(X["ceiling_height"], errors="coerce")
        X["ceiling_height"] = ch.where(
            ch.between(config.CEILING_HEIGHT_MIN, config.CEILING_HEIGHT_MAX)
        )
        return X


class FeatureAdder(DataFrameTransformerMixin, BaseEstimator, TransformerMixin):
    """Конструирует новые признаки из уже исправленных колонок.

    Все признаки детерминированные, ничего не «учат» на данных.
    """

    def __init__(self):
        pass

    ADDED_COLUMNS = [
        "area_per_room",
        "floor_ratio",
        "living_share",
        "kitchen_share",
        "house_age",
        "is_ground_floor",
        "is_top_floor",
        "is_studio",
    ]

    def fit(self, X, y=None):
        return self.set_columns_(X)

    def get_feature_names_out(self, input_features=None):
        names = list(getattr(self, "feature_names_in_", input_features))
        return names + [c for c in self.ADDED_COLUMNS if c not in names]

    def transform(self, X):
        X = X.copy()
        total = pd.to_numeric(X["total_area"], errors="coerce")
        living = pd.to_numeric(X["living_area"], errors="coerce")
        kitchen = pd.to_numeric(X["kitchen_area"], errors="coerce")
        floor = pd.to_numeric(X["floor"], errors="coerce")
        floors_total = pd.to_numeric(X["floors_total"], errors="coerce")
        year_built = pd.to_numeric(X["year_built"], errors="coerce")

        X["area_per_room"] = total / (X["rooms"].clip(lower=0) + 1)
        X["floor_ratio"] = floor / floors_total
        X["living_share"] = living / total
        X["kitchen_share"] = kitchen / total
        X["house_age"] = 2026.0 - year_built
        X["is_ground_floor"] = (floor == 1).astype("float64")
        X["is_top_floor"] = (floor == floors_total).astype("float64")
        X["is_studio"] = (pd.to_numeric(X["rooms"], errors="coerce") == 0).astype("float64")
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Обрезает выбросы числовых колонок по квантилям, выученным на train.

    Квантили считаются в fit (только train), в transform значения просто
    обрезаются до границ. NaN не трогает (им работает SimpleImputer).
    """

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X_num = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce")
        self.lower_bounds_ = X_num.quantile(self.lower)
        self.upper_bounds_ = X_num.quantile(self.upper)
        self.feature_names_in_ = list(X_num.columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return list(input_features if input_features is not None else self.feature_names_in_)

    def transform(self, X):
        X_num = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce")
        return X_num.clip(self.lower_bounds_, self.upper_bounds_, axis=1)
