import pandas as pd

from competesignal.analysis.folds import client_folds


def test_every_line_is_left_out_once_together_with_its_client():
    clients = pd.Series([f"Client {number % 13}" for number in range(100)])
    folds = client_folds(clients)
    assert sum(folds).tolist() == [1] * 100
    for left_out in folds:
        assert not set(clients[left_out]) & set(clients[~left_out])
