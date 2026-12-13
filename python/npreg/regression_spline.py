import warnings
from itertools import combinations
from math import comb

import numpy as np
from scipy import stats

from .base import BaseSmoother


def _daftar_knot(knots):
    """Satu array per prediktor. Skalar atau daftar datar = satu prediktor;
    banyak prediktor: [[knot x1...], [knot x2...]]."""
    if np.ndim(knots) == 0:
        return [np.atleast_1d(np.asarray(knots, dtype = float))]
    if any(np.ndim(k) > 0 for k in knots):
        return [np.asarray(k, dtype = float) for k in knots]
    return [np.asarray(knots, dtype = float)]


def _per_prediktor(v, p, nama, minimum = 0):
    """v skalar atau daftar p nilai -> daftar p bilangan bulat >= minimum."""
    v = [v] * p if np.ndim(v) == 0 else list(v)
    if len(v) != p:
        raise ValueError(f"{nama} harus skalar atau berisi {p} nilai (satu per prediktor)")
    if any(int(a) != a or a < minimum for a in v):
        raise ValueError(f"{nama} harus bilangan bulat >= {minimum}")
    return [int(a) for a in v]


class RegressionSpline(BaseSmoother):
    def __init__(self, knots, degree = 3):
        super().__init__()
        self.knots = _daftar_knot(knots)   # satu array knot per prediktor
        # degree: 1 linier, 2 kuadratik, 3 kubik; skalar atau satu per prediktor
        self.degrees = _per_prediktor(degree, len(self.knots), "degree", minimum = 1)
        self.X = None
        self.beta = None
        self.Xp = None
        self.rank = None

    def _basis(self, X):
        """Matriks desain n x q: kolom 1 (sekali saja), lalu tiap prediktor: x, ..., x^d, (x - knot)+^d."""
        X = self._as2d(X)
        if X.shape[1] != len(self.knots):
            raise ValueError(f"x punya {X.shape[1]} kolom, model dibuat untuk {len(self.knots)} prediktor")
        kolom = [np.ones(len(X))]
        for j, (knots, d) in enumerate(zip(self.knots, self.degrees)):
            x = X[:, j]
            kolom += [x ** e for e in range(1, d + 1)]
            kolom += [np.maximum(x - k, 0) ** d for k in knots]
        return np.column_stack(kolom)

    def _labels(self):
        lab = ["intersep"]
        for j, (knots, d) in enumerate(zip(self.knots, self.degrees), start = 1):
            lab += [f"x{j}^{e}" for e in range(1, d + 1)]
            lab += [f"x{j} knot {k:.3g}" for k in knots]
        return lab

    def fit(self, x, y):
        self.x, self.y = self._check_xy(x,y)
        self.X = self._basis(self.x)
        self.rank = int(np.linalg.matrix_rank(self.X))
        if self.rank >= len(self.y):   # interpolasi: sigma2, df, CV, GCV tidak terdefinisi
            raise ValueError(f"data terlalu sedikit: n={len(self.y)}, rank basis={self.rank}. Kurangi knot/derajat atau tambah data.")
        self.Xp = np.linalg.pinv(self.X)   # X+ = V diag(1/s) U^T, dipakai ulang oleh semua metode
        self.beta = self.Xp @ self.y       # beta = X+ y
        return self

    def smoother_matrix(self):
        self._check_fitted()
        assert self.X is not None and self.Xp is not None
        return np.matmul(self.X, self.Xp)

    def predict(self, x_new):
        self._check_fitted()
        return self._basis(x_new) @ self.beta

    def prediction_matrix(self, x_new):
        return self._basis(x_new) @ self.Xp

    @classmethod
    def select_knots(cls, x, y, n_knots, degree = 3, n_grid = 10, grid = None, max_sweep = 10, metode = "penuh"):
        """p = 1: semua kombinasi dicoba (optimum global).
        p > 1: prediktor dicari bergantian (yang lain ditahan) sampai GCV tidak turun (optimum lokal).
        metode: "penuh" (semua kombinasi per prediktor) atau "greedy" (tambah 1 knot terbaik per langkah,
        jauh lebih cepat untuk n_grid besar, tapi GCV bisa sedikit lebih besar dari optimum)."""
        X, y = cls._check_xy(x, y)
        n, p = X.shape
        nk = _per_prediktor(n_knots, p, "n_knots")
        deg = _per_prediktor(degree, p, "degree", minimum = 1)
        # kolom basis >= n berarti interpolasi (tr(S) = n), GCV tidak terdefinisi
        q = 1 + sum(deg) + sum(nk)
        if q >= n:
            raise ValueError(f"data terlalu sedikit: n={n}, kolom basis={q}. Kurangi n_knots/degree atau tambah data.")

        if grid is None:
            grids = [np.linspace(X[:, j].min(), X[:, j].max(), n_grid)[1:-1] for j in range(p)]
        else:
            grids = [np.unique(np.asarray(g, dtype = float)) for g in _daftar_knot(grid)]
            if len(grids) != p:
                raise ValueError(f"grid harus berisi {p} daftar (satu per prediktor)")
        # knot dengan <= deg data di sebelah kanannya membuat kolom (x-knot)+^d hanya menyentuh sedikit titik
        # (leverage 1, CV tidak terdefinisi): buang kandidat itu
        grids = [g[(X[:, [j]] > g[None, :]).sum(axis = 0) > deg[j]] for j, g in enumerate(grids)]
        if any(len(g) < k for g, k in zip(grids, nk)):
            raise ValueError("kandidat knot (dengan > derajat data di kanannya) lebih sedikit dari n_knots: naikkan n_grid atau kurangi n_knots")
        if metode not in ("penuh", "greedy"):
            raise ValueError("metode harus 'penuh' atau 'greedy'")
        # greedy: tiap langkah mencoba semua kandidat tersisa -> sekitar k * len(grid) fit
        kerja = sum(len(g) * k if metode == "greedy" else comb(len(g), k) for g, k in zip(grids, nk))
        if kerja > 2_000_000:
            warnings.warn(f"{kerja:,} kombinasi per putaran, bisa sangat lama. Kecilkan n_grid atau n_knots.")

        poly = np.column_stack([np.ones(n)] + [X[:, j] ** e for j in range(p) for e in range(1, deg[j] + 1)])
        trunc = [np.maximum(X[:, [j]] - grids[j][None, :], 0) ** deg[j] for j in range(p)]
        eps = np.finfo(float).eps

        def gcv(M):
            U, s, _ = np.linalg.svd(M, full_matrices = False)
            Ur = U[:, s > max(M.shape) * eps * s.max()]
            resid = y - Ur @ (Ur.T @ y)
            return np.mean(resid**2) / (1 - Ur.shape[1] / n) ** 2

        # titik awal (hanya dipakai p > 1): knot tersebar rata di grid tiap prediktor
        idx = [np.linspace(0, len(g) - 1, k + 2)[1:-1].round().astype(int).tolist() if k else []
               for g, k in zip(grids, nk)]
        best_g = np.inf
        for _ in range(max_sweep if p > 1 else 1):
            g_awal = best_g
            for j in range(p):
                tetap = np.hstack([poly] + [trunc[m][:, idx[m]] for m in range(p) if m != j])
                best_j, idx_j = np.inf, None
                if metode == "greedy":
                    pilih, best_j = [], gcv(tetap)
                    for _ in range(nk[j]):                       # tambah 1 knot terbaik per langkah, lalu dikunci
                        g_c, c_best = np.inf, None
                        for c in range(len(grids[j])):
                            if c in pilih:
                                continue
                            g = gcv(np.hstack([tetap, trunc[j][:, pilih + [c]]]))
                            if g < g_c:
                                g_c, c_best = g, c
                        if c_best is None:
                            break
                        pilih.append(c_best)
                        best_j = g_c
                    if len(pilih) == nk[j]:
                        idx_j = sorted(pilih)
                        g_now = gcv(np.hstack([tetap, trunc[j][:, idx[j]]]))   # jangan lebih buruk dari knot sekarang
                        if g_now <= best_j:
                            best_j, idx_j = g_now, list(idx[j])
                else:
                    for c in combinations(range(len(grids[j])), nk[j]):
                        g = gcv(np.hstack([tetap, trunc[j][:, list(c)]]))
                        if g < best_j:
                            best_j, idx_j = g, list(c)
                if idx_j is None:
                    raise ValueError("tidak ada kombinasi knot yang valid: data terlalu sedikit untuk n_knots/degree ini")
                idx[j], best_g = idx_j, best_j
            if g_awal - best_g <= 1e-12 * abs(best_g):
                break

        return cls([g[i] for g, i in zip(grids, idx)], deg).fit(X, y)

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
            print(f"uji tidak bisa dihitung: n={n}, rank X={rank}, df galat={df_res}. Kurangi knot/derajat atau tambah data.")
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
