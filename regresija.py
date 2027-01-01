'''
Sopstvena višestruka linearna regresija preko normalnih jednačina.
'''

import numpy as np


def napravi_matricu(x):
    x = np.array(x, dtype=float)
    jedinice = np.ones((len(x), 1))
    return np.hstack([jedinice, x])


def fit(x, y):
    A = napravi_matricu(x)
    y = np.array(y, dtype=float)
    return np.linalg.solve(A.T @ A, A.T @ y)


def predict(x, b):
    return napravi_matricu(x) @ b


def prilagodjeni_r2(x, y, b):
    y = np.array(y, dtype=float)
    n, p = len(y), len(b) - 1
    sse = np.sum((y - predict(x, b)) ** 2)
    sst = np.sum((y - np.mean(y)) ** 2)
    return 1 - (sse / (n - p - 1)) / (sst / (n - 1))


def t_vrednosti(x, y, b):
    A = napravi_matricu(x)
    n, p = len(A), len(b) - 1
    s2 = np.sum((np.array(y) - A @ b) ** 2) / (n - p - 1)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    return b / se
