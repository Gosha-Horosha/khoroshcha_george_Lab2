"""Сборка sklearn Pipeline предобработки (без модели).

Пайплайн принимает DataFrame с признаками в исходном виде (как в сыром
файле, без целевой переменной) и возвращает матрицу признаков для модели.
Его можно сохранить в joblib и применить к новой выгрузке того же формата.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from modules import config
from modules.transformers import (
    DistrictNormalizer,
    DomainOutlierCleaner,
    FeatureAdder,
    LogicFixer,
    MetroMissingCleaner,
    Winsorizer,
    YesNoEncoder,
)

BINARY_FLAG_COLUMNS = [
    "elevator",
    "appliances",
    "pets_allowed",
    "has_metro",
    "is_ground_floor",
    "is_top_floor",
    "is_studio",
]

# engineered-признаки, добавляемые FeatureAdder (попадают в числовую ветку)
ENGINEERED_NUMERIC = [
    "area_per_room",
    "floor_ratio",
    "living_share",
    "kitchen_share",
    "house_age",
]

NUMERIC_FEATURES = config.NUMERIC_COLUMNS + ENGINEERED_NUMERIC
CATEGORICAL_FEATURES = config.CATEGORICAL_COLUMNS


class ColumnDropper:
    """Удаляет служебные колонки (listing_id, publication_date)."""

    def __init__(self, columns):
        self.columns = list(columns)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.columns if c in X.columns])

    def get_feature_names_out(self, input_features=None):
        return [c for c in (input_features or []) if c not in self.columns]


def build_preprocessing_pipeline(poly_degree: int | None = None) -> Pipeline:
    """
    poly_degree: если задан, в numeric-ветке после scaler добавляется
    PolynomialFeatures(degree=poly_degree, include_bias=False) — полиномы и парные
    взаимодействия числовых признаков (имена сохраняются через set_output=pandas).
    """
    numeric_features = NUMERIC_FEATURES
    categorical_features = CATEGORICAL_FEATURES

    numeric_steps = [
        ("winsorizer", Winsorizer(lower=0.01, upper=0.99)),
        ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("scaler", StandardScaler().set_output(transform="pandas")),
    ]
    if poly_degree:
        numeric_steps.append(
            ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False))
        )
    numeric_branch = Pipeline(steps=numeric_steps)
    categorical_branch = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    binary_branch = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_branch, numeric_features),
            ("categorical", categorical_branch, categorical_features),
            ("binary", binary_branch, BINARY_FLAG_COLUMNS),
        ],
        remainder="drop",
    ).set_output(transform="pandas")

    return Pipeline(
        steps=[
            ("district_normalizer", DistrictNormalizer()),
            ("yes_no_encoder", YesNoEncoder()),
            ("metro_missing", MetroMissingCleaner()),
            ("logic_fixer", LogicFixer()),
            ("domain_outliers", DomainOutlierCleaner()),
            ("feature_adder", FeatureAdder()),
            ("drop_id", ColumnDropper(columns=config.ID_COLUMNS)),
            ("preprocessor", preprocessor),
        ]
    )
