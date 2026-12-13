import warnings
from abc import ABC, abstractmethod

import numpy as np
from scipy import stats


class BaseSmoother(ABC):
    """Kelas abstrak. Induk semua estimator (kernel, local polynomial,
    regression spline, smoothing spline, Fourier)."""
    
    def __init__(self):
        self.x = None
        self.y = None

    ## def wajib ###
    @abstractmethod
    def fit(self, x, y):
        """Simpan data, hitung koefisien, return self."""
    
    @abstractmethod
    def predict(self, x_new):
        """prediksi"""
    
    @abstractmethod
    def prediction_matrix(self, x_new):
        """Matriks L (m x n) sehingga y_hat_baru = L @ y."""
    
    @abstractmethod
    def smoother_matrix(self):
        """Matriks S (n x n) sehingga y_hat = S @ y."""
        
    ### dipakai bersama semua subclass
    def fitted(self):
        self._check_fitted()
        return self.smoother_matrix() @ self.y
    
    def cv(self):
        self._check_fitted()
        S = self.smoother_matrix()
        sisa = 1 - np.diag(S)
        if np.any(sisa < 1e-8):   # leverage 1: residu 0 dibagi 0
            warnings.warn("CV tidak terdefinisi: ada titik dengan S_ii = 1 (mis. hanya satu data di luar sebuah knot). Mengembalikan inf.")
            return np.inf
        return np.mean(((self.y - S @ self.y) / sisa)**2)
    
    def gcv(self):
        self._check_fitted()
        S = self.smoother_matrix()
        y = self.y
        mse = np.mean((y - S @ y)**2)
        sisa = 1 - np.trace(S)/len(y)
        if sisa < 1e-8:   # tr(S) = n: interpolasi
            warnings.warn("GCV tidak terdefinisi: tr(S) = n (interpolasi). Mengembalikan inf.")
            return np.inf
        return mse / sisa**2
    
    def _resid_stat(self):
        self._check_fitted()
        y = self.y
        A = np.eye(len(y)) - self.smoother_matrix()
        M = A.T @ A
        d1, d2 = np.trace(M), (M * M).sum()   # M simetrik: tr(M M) = jumlah kuadrat elemen
        return np.sum((A @ y) ** 2) / d1, d1 ** 2 / d2
    
    def predict_ci(self, x_new, alpha = 0.05):
        self._check_fitted()
        L = self.prediction_matrix(x_new)
        fit = L @ self.y
        sigma2, df = self._resid_stat()
        se = np.sqrt(sigma2 * (L**2).sum(axis = 1))
        t = stats.t.ppf(1 - alpha/2, df)
        return fit, fit - t * se, fit + t * se
        
    #### helper ####
    @staticmethod
    def _as2d(x):
        """x 1-D (n,) jadi kolom (n,1); x 2-D (n,p) dibiarkan. Satu prediktor atau banyak."""
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2:
            raise ValueError("x harus 1-D (n,) atau 2-D (n, p)")
        return x

    @staticmethod
    def _check_xy(x, y):
        x = BaseSmoother._as2d(x)
        y = np.asarray(y, dtype=float)

        if y.ndim != 1:
            raise ValueError("y harus 1-D")
        if len(x) != len(y):
            raise ValueError("x dan y harus sama panjang")
        if len(x) == 0:
            raise ValueError("data kosong")
        return x, y

    def _check_fitted(self):
        if self.x is None:
            raise RuntimeError("panggil fit(x,y) dulu")