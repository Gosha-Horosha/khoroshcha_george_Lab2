import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules import config


def main() -> None:
    parser = argparse.ArgumentParser(description="Предсказание rent_rub на тестовых данных (полный Pipeline из models/)")
    parser.add_argument("--model", default=str(config.MODELS_DIR / "best_model.joblib"), help="путь к .joblib с полным Pipeline")
    parser.add_argument("--input", default=str(config.INTERIM_TEST_FILE), help="тестовый csv (TSV, utf-8)")
    parser.add_argument("--output", default="predictions.csv", help="куда сохранить предсказания")
    args = parser.parse_args()

    model = joblib.load(args.model)
    df = pd.read_csv(
        args.input,
        sep=config.RAW_SEPARATOR,
        encoding=config.RAW_ENCODING,
        keep_default_na=False,
        na_values=[""],
    )
    predictions = model.predict(df)

    out = pd.DataFrame({"rent_rub_pred": predictions})
    if "listing_id" in df.columns:
        out.insert(0, "listing_id", df["listing_id"].values)
    out.to_csv(args.output, index=False)
    print(f"Сохранено {len(out)} предсказаний в {args.output}")


if __name__ == "__main__":
    main()
