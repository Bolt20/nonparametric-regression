import warnings
from abc import ABC, abstractmethod

import numpy as np
from scipy import stats


def _per_prediktor(v, p, nama, minimum = 0):
    """v skalar atau daftar p nilai -> daftar p bilangan bulat >= minimum."""
    v = [v] * p if np.ndim(v) == 0 else list(v)
    if len(v) != p:
        raise ValueError(f"{nama} harus skalar atau berisi {p} nilai (satu per prediktor)")
    if any(int(a) != a or a < minimum for a in v):
        raise ValueError(f"{nama} harus bilangan bulat >= {minimum}")
    return [int(a) for a in v]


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
        sisa = 1 - np.trace(S)/S.shape[0]
        if sisa < 1e-8:   # tr(S) = n: interpolasi
            warnings.warn("GCV tidak terdefinisi: tr(S) = n (interpolasi). Mengembalikan inf.")
            return np.inf
        return mse / sisa**2
    
    def _resid_stat(self):
        self._check_fitted()
        y = self.y
        S = self.smoother_matrix()
        A = np.eye(S.shape[0]) - S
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


class BasisSmoother(BaseSmoother):
    """Estimator regresi berbasis matriks desain X (regression spline, Fourier): y_hat = X beta.
    Subclass mengisi X, Xp (= pinv X), beta, rank saat fit() dan mendefinisikan _labels()."""

    def __init__(self):
        super().__init__()
        self.X = None
        self.beta = None
        self.Xp = None
        self.rank = None

    @abstractmethod
    def _labels(self):
        """Nama tiap kolom X (urutan sama dengan _basis), dipakai summary()."""

    def summary(self, alpha = 0.05):
        self._check_fitted()
        assert self.y is not None
        assert self.X is not None and self.beta is not None
        assert self.Xp is not None
        n = len(self.y)
        assert self.rank is not None
        rank = self.rank
        df_res = n - rank

        yhat = self.X @ self.beta
        sse = np.sum((self.y - yhat)**2)
        ssr = np.sum((yhat - self.y.mean()) ** 2)
        # data terlalu sedikit / fit sempurna: sigma2 tidak terdefinisi, uji t dan F tidak bisa dihitung
        if rank < 2 or sse <= 1e-12 * (sse + ssr):
            print(f"uji tidak bisa dihitung: n={n}, rank X={rank}, df galat={df_res}. Kurangi jumlah basis (knot/derajat/J) atau tambah data.")
            return
        sigma2 = sse/df_res

        # uji t
        se = np.sqrt(sigma2 * (self.Xp ** 2).sum(axis = 1))
        ada = se > 0
        t = np.where(ada, self.beta / np.where(ada, se, 1), 0.0)
        p_t = np.where(ada, 2 * stats.t.sf(np.abs(t), df_res), 1.0)

        # uji f
        F = (ssr/(rank - 1))/(sse / df_res)
        p_F = stats.f.sf(F, rank - 1, df_res)

        r2 = ssr/(ssr+sse)

        keputusan = lambda p: "Tolak H0 *" if p < alpha else "Gagal tolak H0"
        fp = lambda p: "<0.0001" if p < 1e-4 else f"{p:.4f}"   # p-value yang sangat kecil
        lab = self._labels()
        header = ["beta", "nilai beta", "nilai t statistik", "p-value", "keputusan"]
        rows = [[f"beta{j} ({lab[j]})", f"{self.beta[j]:.4f}", f"{t[j]:.4f}", fp(p_t[j]), keputusan(p_t[j])]
                if ada[j] else [f"beta{j} ({lab[j]})", f"{self.beta[j]:.4f}", "-", "-", "tidak terestimasi"]
                for j in range(len(self.beta))]
        w = [max(len(r[c]) for r in [header] + rows) for c in range(5)]   # lebar tiap kolom
        garis = "+" + "+".join("-" * (lebar + 2) for lebar in w) + "+"

        def baris(r):   # nama dan keputusan rata kiri, angka rata kanan
            sel = [r[0].ljust(w[0]), r[1].rjust(w[1]), r[2].rjust(w[2]),
                   r[3].rjust(w[3]), r[4].ljust(w[4])]
            return "| " + " | ".join(sel) + " |"

        print(garis)
        print(baris(header))
        print(garis)
        for r in rows:
            print(baris(r))
        print(garis)
        print(f"nilai f statistik + p-value + keputusan = {F:.4f} | {fp(p_F)} | {keputusan(p_F)}")
        print(f"r^2 = {r2:.4f}")
        print(f"* signifikan pada alpha = {alpha}")
        return {"beta": self.beta, "t": t, "p_t": p_t, "F": F, "p_F": p_F, "r2": r2}
