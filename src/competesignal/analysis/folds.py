"""Leave out one group of clients at a time, to try a result on clients it has not seen.

All lines of a client are in the same group. Otherwise the same client would be on both sides, and
the result would look better than it is.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

FOLDS = 5


def client_folds(clients: pd.Series) -> list[np.ndarray]:
    """For each group, which lines are left out."""
    folds = []
    for _, left_out in GroupKFold(FOLDS).split(clients, groups=clients):
        chosen = np.zeros(len(clients), dtype=bool)
        chosen[left_out] = True
        folds.append(chosen)
    return folds
