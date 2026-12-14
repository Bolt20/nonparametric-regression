import warnings
from itertools import combinations
from math import comb

import numpy as np

from .base import BasisSmoother, _per_prediktor


def _daftar_knot(knots):
    """Satu array per prediktor. Skalar atau daftar datar = satu prediktor;
    banyak prediktor: [[knot x1...], [knot x2...]]."""
    if np.ndim(knots) == 0:
        return [np.atleast_1d(np.asarray(knots, dtype = float))]
    if any(np.ndim(k) > 0 for k in knots):
        return [np.asarray(k, dtype = float) for k in knots]
    return [np.asarray(knots, dtype = float)]


class RegressionSpline(BasisSmoother):
    def __init__(self, knots, degree = 3):
        super().__init__()
        self.knots = _daftar_knot(knots)   # satu array knot per prediktor
        # degree: 1 linier, 2 kuadratik, 3 kubik; skalar atau satu per prediktor
        self.degrees = _per_prediktor(degree, len(self.knots), "degree", minimum = 1)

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
        self.x = None   # fit yang gagal tidak boleh meninggalkan model yang tampak sudah di-fit
        x, y = self._check_xy(x, y)
        self.X = self._basis(x)
        self.rank = int(np.linalg.matrix_rank(self.X))
        if self.rank >= len(y):   # interpolasi: sigma2, df, CV, GCV tidak terdefinisi
            raise ValueError(f"data terlalu sedikit: n={len(y)}, rank basis={self.rank}. Kurangi knot/derajat atau tambah data.")
        self.Xp = np.linalg.pinv(self.X)   # X+ = V diag(1/s) U^T, dipakai ulang oleh semua metode
        self.beta = self.Xp @ y            # beta = X+ y
        self.x, self.y = x, y
        return self

    def smoother_matrix(self):
        self._check_fitted()
        assert self.X is not None and self.Xp is not None
        return np.matmul(self.X, self.Xp)

    def predict(self, x_new):
        self._check_fitted()
        return self._basis(x_new) @ self.beta

    def prediction_matrix(self, x_new):
        self._check_fitted()
        return self._basis(x_new) @ self.Xp

    @classmethod
    def select_knots(cls, x, y, n_knots, degree = 3, n_grid = 10, grid = None, max_sweep = 10, metode = "penuh", min_jarak = 0.05):
        """p = 1: semua kombinasi dicoba (optimum global).
        p > 1: prediktor dicari bergantian (yang lain ditahan) sampai GCV tidak turun (optimum lokal).
        metode: "penuh" (semua kombinasi per prediktor) atau "greedy" (tambah 1 knot terbaik per langkah,
        jauh lebih cepat untuk n_grid besar, tapi GCV bisa sedikit lebih besar dari optimum).
        min_jarak: jarak minimum antar knot sebagai fraksi rentang x (0 = tanpa batas)."""
        if metode not in ("penuh", "greedy"):
            raise ValueError("metode harus 'penuh' atau 'greedy'")
        if not 0 <= min_jarak < 1:
            raise ValueError("min_jarak adalah fraksi rentang x, harus 0 <= min_jarak < 1")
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

        jarak = [min_jarak * np.ptp(X[:, j]) - 1e-9 for j in range(p)]
        # grids terurut naik, jadi indeks c terurut -> selisih berurutan = jarak antar knot
        renggang = lambda j, c: len(c) < 2 or np.diff(grids[j][c]).min() >= jarak[j]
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
                            if c in pilih or any(abs(grids[j][c] - grids[j][i]) < jarak[j] for i in pilih):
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
                        if renggang(j, idx[j]):   # jangan lebih buruk dari knot sekarang (jika memenuhi min_jarak)
                            g_now = gcv(np.hstack([tetap, trunc[j][:, idx[j]]]))
                            if g_now <= best_j:
                                best_j, idx_j = g_now, list(idx[j])
                else:
                    for c in combinations(range(len(grids[j])), nk[j]):
                        c = list(c)
                        if not renggang(j, c):
                            continue
                        g = gcv(np.hstack([tetap, trunc[j][:, c]]))
                        if g < best_j:
                            best_j, idx_j = g, c
                if idx_j is None:
                    raise ValueError("tidak ada kombinasi knot yang valid: kecilkan min_jarak, naikkan n_grid, atau kurangi n_knots/degree")
                idx[j], best_g = idx_j, best_j
            if g_awal - best_g <= 1e-12 * abs(best_g):
                break

        return cls([g[i] for g, i in zip(grids, idx)], deg).fit(X, y)
