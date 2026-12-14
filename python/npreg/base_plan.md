# Rencana `base.py`: `BaseSmoother`

Kelas abstrak induk semua estimator. Semua estimator adalah linear smoother: `ŷ = S y`.

| No | Komponen | Jenis | Isi / tugas | Rumus / catatan |
|----|----------|-------|-------------|-----------------|
| 1 | `class BaseSmoother(ABC)` | kelas abstrak | Induk semua estimator (kernel, local polynomial, regression spline, smoothing spline, Fourier) | `from abc import ABC, abstractmethod` |
| 2 | `__init__(self)` | konkret | Menyiapkan state: `self.x = None`, `self.y = None` | Parameter penghalus (`h`, `lambda`, jumlah knot, `J`) didefinisikan di constructor **subclass**, bukan di sini |
| 3 | `fit(x, y)` | abstract | Subclass menyimpan data dan menghitung koefisien | Mengembalikan `self` |
| 4 | `predict(x_new)` | abstract | Prediksi di titik baru | Dipanggil setelah `fit` |
| 5 | `smoother_matrix()` | abstract | Mengembalikan matriks `S` (n × n) di titik data | `ŷ = S y` |
| 5b | `prediction_matrix(x_new)` | abstract | Matriks `L` (m × n) di titik baru | `ŷ_baru = L y` |
| 6 | `fitted()` | konkret | Nilai fit di titik data | `S @ y` |
| 7 | `cv()` | konkret | Leave-one-out CV dari `S`, tanpa fit ulang | `mean(((y - ŷ) / (1 - diag(S)))²)`. Jika ada `S_ii = 1` (pembagi < 1e-8): `warnings.warn` lalu return `inf` |
| 8 | `gcv()` | konkret | Generalized CV dari `S` | `MSE / (1 - tr(S)/n)²`. Jika `tr(S) = n` (interpolasi, pembagi < 1e-8): `warnings.warn` lalu return `inf` |
| 8b | `predict_ci(x_new, alpha = 0.05)` dan `_resid_stat()` | konkret | Pita kepercayaan dari `L` dan `S`. Return `(fit, batas_bawah, batas_atas)`. `_resid_stat()` return `(σ², df)`: `σ² = ‖(I-S)y‖²/d1`, `df = d1²/d2`, `M = (I-S)ᵀ(I-S)` | `d1 = tr(M)`, `d2 = tr(M²)`. `se = sqrt(σ² · Σⱼ L_ij²)`, kuantil `t` dengan `df` di atas (`scipy.stats.t`) |
| 9 | `_as2d(x)`, `_check_xy(x, y)` | konkret (helper, static) | Validasi input: `x` 1-D atau 2-D `(n, p)`, `y` 1-D, panjang sama, tidak kosong | Dipanggil di awal `fit` oleh subclass |
| 10 | `_check_fitted()` | konkret (helper) | Error jelas jika `predict`, `cv` atau `gcv` dipanggil sebelum `fit` | Cek `self.x is None`, raise `RuntimeError("panggil fit(x,y) dulu")` |

## Tidak dimasukkan ke `base.py`

- Plot dan baca data: urusan notebook. Pencarian parameter (mis. `select_knots`, `select_J`) ada di subclass.
- Basis, knot, atau kernel: urusan subclass.

## Urutan menulis

1. Kerangka kelas + abstract method (no 1-5).
2. `_check_xy` dan `_check_fitted` (no 9-10).
3. `fitted`, `cv`, `gcv` (no 6-8).
4. Uji kecil: subclass tiruan dengan `S = I` (atau `S = H` dari regresi linear), cek `gcv()` dan `cv()` terhadap hitungan manual.
