"""Training and test periods (docs/SCOPE.md section 7): days 1-21 of every month train, days 22-end test."""
import numpy as np

TRAIN_LAST_DAY = 21


def is_training_hour(hours: np.ndarray) -> np.ndarray:
    """True for hours (datetime64[h]) that fall on days 1-21 of their month."""
    day = (hours.astype("datetime64[D]") - hours.astype("datetime64[M]")).astype(int) + 1
    return day <= TRAIN_LAST_DAY
