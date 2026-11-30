"""Разбиение данных на train / val / test с фиксированным random_state."""

from sklearn.model_selection import train_test_split

from modules import config


def split_train_val_test(df):
    """Отделяет test, затем делит остаток на train и val.

    Возвращает (train_df, val_df, test_df) с сохранением исходных индексов —
    по ним можно вернуть сырые строки из исходного файла. Функция
    детерминирована (RANDOM_STATE).
    """
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    val_share = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_share, random_state=config.RANDOM_STATE
    )
    return train, val, test
