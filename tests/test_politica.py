import sys
import numpy as np

sys.path.append("src")
from politica import simular


def test_simular():
    r = simular(np.array([0, 1]), np.array([0.05, 0.50]),
                np.array([1000.0, 1000.0]), corte=0.2)
    assert r["aprovacao"] == 0.5
    assert r["lucro"] == 100.0