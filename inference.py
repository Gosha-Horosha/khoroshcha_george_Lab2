import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules import config
from modules.load_data import load_raw


def predict(model, df: pd.DataFrame) -> pd.Series:
    X = df.drop(columns=[config.TARGET]) if config.TARGET in df.columns else df
    return pd.Series(model.predict(X), index=df.index, name="predict")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Предсказание rent_rub на сырой тестовой выборке (полный Pipeline из models/)"
    )
    parser.add_argument("--test_path", required=True, help="путь к сырому тестовому файлу (TSV, utf-8)")
    parser.add_argument("--model", default=str(config.MODELS_DIR / "best_model.joblib"),
                        help="путь к .joblib с полным Pipeline (по умолчанию models/best_model.joblib)")
    args = parser.parse_args()

    test_path = Path(args.test_path)
    model = joblib.load(args.model)
    df = load_raw(test_path)

    df["predict"] = predict(model, df)
    stem = test_path.stem
    predicts_path = test_path.with_name(f"{stem}_predicts.csv")
    df.to_csv(predicts_path, sep=config.RAW_SEPARATOR, encoding=config.RAW_ENCODING, index=False)
    print(f"Предсказания сохранены: {predicts_path} ({len(df)} строк, тестовая выборка + колонка 'predict')")

    if config.TARGET in df.columns:
        y = pd.to_numeric(df[config.TARGET], errors="coerce")
        metrics = (
            f"R2={r2_score(y, df['predict'])}"
            f"|MAE={mean_absolute_error(y, df['predict'])}"
            f"|RMSE={root_mean_squared_error(y, df['predict'])}"
        )
        metrics_path = test_path.with_name(f"{stem}_metrics.txt")
        metrics_path.write_text(metrics + "\n", encoding="utf-8")
        print(f"Метрики на тесте сохранены: {metrics_path}")
        print(metrics)


if __name__ == "__main__":
    main()
