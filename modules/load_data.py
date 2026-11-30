"""Загрузка и первичная (до разбиения) очистка сырых данных.

Здесь только операции, которые не «учатся» на данных:
чтение файла, приведение типов, удаление точных дублей и строк
с пустой целевой переменной.
"""

import numpy as np
import pandas as pd

from modules import config


def load_raw(path=config.RAW_FILE, as_str: bool = False) -> pd.DataFrame:
    """Читает сырой файл в исходном формате (TSV, utf-8).

    as_str=True — все колонки как строки (dtype=str), чтобы interim-сплиты
    сохранялись дословно, как в исходнике (кодировка/разделитель/значения)."""
    df = pd.read_csv(
        path,
        sep=config.RAW_SEPARATOR,
        encoding=config.RAW_ENCODING,
        dtype=str if as_str else None,
        keep_default_na=False,
        na_values=[""],
    )
    return df


def parse_types(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит колонки к рабочим типам.

    - числовые колонки -> float;
    - publication_date -> datetime (формат обнаружен на этапе 01);
    - категориальные остаются строками, только убираются пробелы по краям.
    """
    df = df.copy()
    for col in config.NUMERIC_COLUMNS + [config.TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["publication_date"] = pd.to_datetime(
        df["publication_date"], format=config.RAW_DATE_FORMAT, errors="coerce"
    )
    for col in config.CATEGORICAL_COLUMNS + config.YES_NO_COLUMNS:
        s = df[col].astype("string").str.strip()
        # object-тип с np.nan: SimpleImputer из sklearn не работает с pandas NA
        df[col] = s.to_numpy(dtype="object", na_value=np.nan)
    return df


def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет полные дубли строк (остаются первые вхождения).

    Индексы не сбрасываются: по ним строки сплитовых выборок мапятся
    на сырые данные, чтобы сохранить тест в исходном виде.
    """
    return df.drop_duplicates()


def drop_missing_target(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет строки без целевой переменной."""
    return df.dropna(subset=[config.TARGET])


def prepare_before_split(df: pd.DataFrame) -> pd.DataFrame:
    """Вся допустимая до разбиения очистка: типы -> дубли -> пустой target."""
    df = parse_types(df)
    df = drop_exact_duplicates(df)
    df = drop_missing_target(df)
    return df
