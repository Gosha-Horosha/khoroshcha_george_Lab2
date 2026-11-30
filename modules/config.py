"""Общие константы лабораторной работы 2 (вариант 33)."""

from pathlib import Path

# --- воспроизводимость ---
RANDOM_STATE = 42

# --- пути (относительно корня репозитория) ---
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_INTERIM_DIR = ROOT_DIR / "data" / "interim"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

RAW_FILE = DATA_RAW_DIR / "rent_v33.csv"
INTERIM_TEST_FILE = DATA_INTERIM_DIR / "rent_v33_test.csv"
INTERIM_TRAIN_FILE = DATA_INTERIM_DIR / "rent_v33_train.csv"
INTERIM_VAL_FILE = DATA_INTERIM_DIR / "rent_v33_val.csv"

PROCESSED_TRAIN_FEATURES = DATA_PROCESSED_DIR / "train_features.csv"
PROCESSED_TRAIN_TARGET = DATA_PROCESSED_DIR / "train_target.csv"
PROCESSED_VAL_FEATURES = DATA_PROCESSED_DIR / "val_features.csv"
PROCESSED_VAL_TARGET = DATA_PROCESSED_DIR / "val_target.csv"

PREPROCESSING_JOBLIB = MODELS_DIR / "preprocessing_pipeline.joblib"

# --- формат сырого файла (установлен на этапе 01) ---
RAW_ENCODING = "utf-8"
RAW_SEPARATOR = "\t"
RAW_DATE_FORMAT = "%m/%d/%Y"

TARGET = "rent_rub"
ID_COLUMNS = ["listing_id", "publication_date"]

# --- пропорции разбиения train / val / test (test выделяется первым) ---
TEST_SIZE = 0.20
VAL_SIZE = 0.20  # доля от исходного объёма

# --- доменные правила, найденные в аудите ---
# заглушка «нет метро» (маркер отсутствия данных) в metro_distance_m
METRO_NO_DATA_VALUE = 99999.0
# физически возможная граница расстояния до центра (км);
# всё, что больше, — явные ошибки ввода (в файле это значения от 3400 до 15600)
DISTANCE_TO_CENTER_MAX_KM = 25.0
# разумные границы высоты потолков, м; всё остальное — ошибки
CEILING_HEIGHT_MIN = 2.2
CEILING_HEIGHT_MAX = 4.0

# --- категории ---
YES_NO_COLUMNS = ["elevator", "appliances", "pets_allowed"]

NUMERIC_COLUMNS = [
    "year_built",
    "floors_total",
    "floor",
    "rooms",
    "total_area",
    "living_area",
    "kitchen_area",
    "ceiling_height",
    "balcony",
    "metro_distance_m",
    "distance_to_center_km",
    "description_length",
    "owner_rating",
    "max_tenants",
]

CATEGORICAL_COLUMNS = [
    "district",
    "house_type",
    "renovation",
    "furniture",
    "parking",
    "seller_type",
]

BINARY_COLUMNS = YES_NO_COLUMNS  # + флаги, добавляемые трансформерами

# справочник канонизации районов (ключ — вариант из сырых данных,
# значение — каноничное имя); применяется ПОСЛЕ strip/lower/омоглифов
DISTRICT_ALIASES = {
    "центр.": "центральный",
    "пром.": "промышленный",
    "ж/д": "железнодорожный",
    "ж/д район": "железнодорожный",
    "зареченский": "заречный",
    "ленинскийй": "ленинский",
    "кировскии": "кировский",
    "перво-майский": "первомайский",
}

# каноничный набор районов (после нормализации)
CANONICAL_DISTRICTS = [
    "железнодорожный",
    "заречный",
    "кировский",
    "ленинский",
    "лесной",
    "октябрьский",
    "первомайский",
    "промышленный",
    "северный",
    "советский",
    "центральный",
    "южный",
]
