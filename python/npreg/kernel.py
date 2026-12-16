import numpy as np

from .base import BaseSmoother


def gaussian(u):
    return 1/(np.sqrt(2 * np.pi)) * (np.exp(-u**2/2))


def epanechnikov(u):
    return np.where(np.abs(u) <= 1, (3/4) * (1 - u ** 2), 0)


def uniform(u):
    return np.where(np.abs(u) <= 1, 1/2, 0)


def triangular(u):
    return np.where(np.abs(u) <= 1, 1 - np.abs(u), 0)


def biweight(u):
    return np.where(np.abs(u) <= 1, (15/16) * (1 - u ** 2) ** 2, 0)


def triweight(u):
    return np.where(np.abs(u) <= 1, (35/32) * (1 - u ** 2) ** 3, 0)


def cosine(u):
    return np.where(np.abs(u) <= 1, (np.pi/4) * np.cos(np.pi * u / 2), 0)


_KERNELS = {
    "gaussian": gaussian,
    "epanechnikov": epanechnikov,
    "uniform": uniform,
    "triangular": triangular,
    "biweight": biweight,
    "triweight": triweight,
    "cosine": cosine,
}


def _cek_kernel(kernel):
    if callable(kernel):
        return kernel
    if kernel not in _KERNELS:
        raise ValueError(f"kernel harus salah satu dari {list(_KERNELS)} atau sebuah fungsi")
    return _KERNELS[kernel]


def _per_kernel(kernel, p):
    ks = [kernel] * p if isinstance(kernel, str) or callable(kernel) else list(kernel)
    if len(ks) != p:
        raise ValueError(f"kernel harus tunggal atau berisi {p} nilai (satu per prediktor)")
    return [_cek_kernel(k) for k in ks]


def _per_h(h, p):
    hs = [h] * p if np.ndim(h) == 0 else list(h)
    if len(hs) != p:
        raise ValueError(f"h harus skalar atau berisi {p} nilai (satu per prediktor)")
    if any(a <= 0 for a in hs):
        raise ValueError("h harus > 0")
    return np.array(hs, dtype = float)


class KernelRegression(BaseSmoother):
    def __init__(self, h, kernel = "gaussian"):
        super().__init__()
        self.h = h
        self.kernel = kernel
        self.hs = None
        self.ks = None

    def _bobot(self, x_new):
        self._check_fitted()
        x_new = self._as2d(x_new)
        if x_new.shape[1] != self.x.shape[1]:  # ty: ignore[missing-union-attribute]
            raise ValueError(f"x punya {x_new.shape[1]} kolom, model dibuat untuk {self.x.shape[1]} prediktor")  # ty: ignore[missing-union-attribute]
        U = (x_new[:, None, :] - self.x[None, :, :]) / self.hs  # ty: ignore[not-subscriptable]
        return np.prod([k(U[:, :, j]) for j, k in enumerate(self.ks)], axis = 0)  # ty: ignore[invalid-argument-type]

    def fit(self, x, y):
        self.x = None
        x, y = self._check_xy(x, y)
        p = x.shape[1]
        self.hs = _per_h(self.h, p)
        self.ks = _per_kernel(self.kernel, p)
        self.x, self.y = x, y
        return self

    def prediction_matrix(self, x_new):
        W = self._bobot(x_new)
        total = W.sum(axis = 1, keepdims = True)
        if np.any(total <= 0):
            raise ValueError("ada titik baru di luar jangkauan kernel (semua bobot 0): perbesar h atau pakai titik yang lebih dekat ke data")
        return W / total

    def predict(self, x_new):
        self._check_fitted()
        return self.prediction_matrix(x_new) @ self.y

    def smoother_matrix(self):
        self._check_fitted()
        return self.prediction_matrix(self.x)

    @staticmethod
    def rule_of_thumb(x):
        x = BaseSmoother._as2d(x)
        sd = x.std(axis = 0, ddof = 1)
        iqr = np.subtract(*np.percentile(x, [75, 25], axis = 0)) / 1.34
        h = 0.9 * np.where(iqr > 0, np.minimum(sd, iqr), sd) * len(x) ** (-1/5)
        if np.any(h <= 0):
            raise ValueError("ada prediktor konstan: h awal tidak bisa dihitung, isi h_grid sendiri")
        return h

    @classmethod
    def select_h(cls, x, y, h_grid = None, kernel = "gaussian"):
        x, y = cls._check_xy(x, y)
        if h_grid is None:
            h_grid = [c * cls.rule_of_thumb(x) for c in np.geomspace(0.25, 4, 25)]
        best = None

        for h in h_grid:
            m = cls(h, kernel).fit(x, y)
            g = m.gcv()
            if best is None or g < best[0]:
                best = (g, m)

        if best is None:
            raise ValueError("h_grid harus berisi minimal satu nilai")
        return best[1]
