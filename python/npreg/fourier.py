import itertools

import numpy as np

from .base import BasisSmoother, _per_prediktor

_BASIS = ("cos", "sin", "sincos")


def _cek_basis(basis):
    if any(b not in _BASIS for b in ([basis] if isinstance(basis, str) else basis)):
        raise ValueError("basis harus 'cos', 'sin', atau 'sincos' (skalar atau satu per prediktor)")


def _per_basis(basis, p):
    """basis skalar atau daftar p nilai -> daftar p basis."""
    bases = [basis] * p if isinstance(basis, str) else list(basis)
    if len(bases) != p:
        raise ValueError(f"basis harus skalar atau berisi {p} nilai (satu per prediktor)")
    return bases


class FourierSeries(BasisSmoother):
    def __init__(self, J = 1, basis = "sincos"):
        super().__init__()
        _cek_basis(basis)
        self.J = J # jumlah osilasi
        self.basis = basis
        self.Js = None
        self.bases = None
        
    def _basis(self, X):
        X = self._as2d(X)
        if self.Js is None:
            raise ValueError("model belum di-fit")
        if X.shape[1] != len(self.Js):
            raise ValueError(f"x punya {X.shape[1]} kolom, model dibuat untuk {len(self.Js)} prediktor")
        
        return np.column_stack([kolom(X) for _, kolom in self._suku()])

    def _suku(self):
        """Daftar (label, fungsi X -> kolom) sesuai urutan kolom X. Satu-satunya tempat urutan ditulis,
        dipakai _basis dan _labels."""
        suku = [("intersep", lambda X: np.ones(len(X)))]
        for j, (J, b) in enumerate(zip(self.Js, self.bases), start = 1):  # ty: ignore[invalid-argument-type]
            suku.append((f"x{j}", lambda X, j = j: X[:, j - 1]))
            for k in range(1, J + 1):
                if b in ("cos", "sincos"):
                    suku.append((f"cos({k}x{j})", lambda X, j = j, k = k: np.cos(k * X[:, j - 1])))
                if b in ("sin", "sincos"):
                    suku.append((f"sin({k}x{j})", lambda X, j = j, k = k: np.sin(k * X[:, j - 1])))
        return suku

    def _labels(self):
        return [label for label, _ in self._suku()]

    def fit(self, x, y):
        self.x = None   # fit yang gagal tidak boleh meninggalkan model yang tampak sudah di-fit
        x, y = self._check_xy(x, y)
        p = x.shape[1]
        self.Js = _per_prediktor(self.J, p, "J", minimum = 1)
        self.bases = _per_basis(self.basis, p)
        self.X = self._basis(x)
        self.rank = int(np.linalg.matrix_rank(self.X))
        if self.rank >= len(y):
            raise ValueError(f"data terlalu sedikit: n={len(y)}, rank basis={self.rank}. Kurangi J atau tambah data.")
        self.Xp = np.linalg.pinv(self.X)
        self.beta = self.Xp @ y
        self.x, self.y = x, y
        return self
    
    def smoother_matrix(self):
        self._check_fitted()
        return self.X @ self.Xp  # ty: ignore[unsupported-operator]
    
    def predict(self, x_new):
        self._check_fitted()
        return self._basis(x_new) @ self.beta
    
    def prediction_matrix(self, x_new):
        self._check_fitted()
        return self._basis(x_new) @ self.Xp
    
    @classmethod
    def select_J(cls, x, y, J_max = 10, basis = "sincos"):
        x, y = cls._check_xy(x, y)
        p = x.shape[1]
        J_max = _per_prediktor(J_max, p, "J_max", minimum = 1)
        if basis is not None:
            _cek_basis(basis)
        pilihan = [_BASIS] * p if basis is None else [(b,) for b in _per_basis(basis, p)]
        per_prediktor = [list(itertools.product(range(1, m+1), b)) for m, b in zip(J_max, pilihan)]
        best = None
        for kombinasi in itertools.product(*per_prediktor):
            Js = [c[0] for c in kombinasi]
            bases = [c[1] for c in kombinasi]
            try:
                m = cls(Js, bases).fit(x, y)
            except ValueError:   # semua input sudah divalidasi di atas: yang tersisa hanya rank >= n
                continue
            g = m.gcv()
            
            if best is None or g < best[0]:
                best = (g,m)
        
        if best is None:
            raise ValueError("data terlalu sedikit bahkan untuk J = 1")
        return best[1]
    
    
    