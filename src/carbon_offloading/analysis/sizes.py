"""E9: results by job size (docs/SCOPE.md section 7, "E9's job sizes").

daggen's sizes are test sets of their own. Alibaba requests already span 10-50 steps, so their results are
summarised per size band, each band reported like a test set of its own.
"""
from typing import Dict

import pandas as pd

from .summary import summarise

SIZE_BANDS = ((10, 19), (20, 29), (30, 39), (40, 50))


def by_size_band(rows: pd.DataFrame, steps: Dict[str, int]) -> pd.DataFrame:
    """The summary of Alibaba rows per size band; `steps` gives each request's number of steps by trace id."""
    rows = rows[rows["test_set"] == "alibaba"]
    size = rows["source"].map(steps)
    band = pd.Series("", index=rows.index)
    for low, high in SIZE_BANDS:
        band[(size >= low) & (size <= high)] = "alibaba {}-{}".format(low, high)
    return summarise(rows.assign(test_set=band))
