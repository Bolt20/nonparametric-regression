"""Tes npreg. Jalankan dari folder python/:  python -m pytest"""
import numpy as np
import pytest  # ty: ignore[import-not-found]
from npreg import FourierSeries, RegressionSpline
from scipy.interpolate import make_lsq_spline

CLASSES = [lambda: RegressionSpline([2.0, 4.0]), lambda: FourierSeries(2)]


@pytest.fixture
def data():
    r = np.random.default_rng(0)
    x = np.sort(r.uniform(0, 6, 80))
    return x, np.sin(x) + r.normal(0, 0.2, 80)


@pytest.fixture
def data2():
    r = np.random.default_rng(1)
    X = r.uniform(0, 2 * np.pi, (120, 2))
    return X, np.cos(X[:, 0]) + np.sin(2 * X[:, 1]) + r.normal(0, 0.2, 120)


# ---- pembandingan dengan pustaka lain (klaim README) ----

def test_spline_cocok_dengan_scipy(data):
    x, y = data
    knots = [2.0, 4.0]
    m = RegressionSpline(knots, degree=3).fit(x, y)
    t = np.r_[[x[0]] * 4, knots, [x[-1]] * 4]   # basis truncated power dan B-spline merentang ruang yang sama
    assert np.allclose(m.fitted(), make_lsq_spline(x, y, t, k=3)(x), atol=1e-6)


def test_fourier_cocok_dengan_lstsq(data):
    x, y = data
    m = FourierSeries(2, "sincos").fit(x, y)
    C = np.column_stack([np.ones_like(x), x, np.cos(x), np.sin(x), np.cos(2 * x), np.sin(2 * x)])
    assert np.allclose(m.fitted(), C @ np.linalg.lstsq(C, y, rcond=None)[0])


def test_cv_pintasan_sama_dengan_leave_one_out(data):
    x, y = data
    x, y = x[::3], y[::3]   # sebaran merata di 0..6, supaya tiap knot punya cukup data di kanannya
    m = RegressionSpline([2.0, 4.0]).fit(x, y)
    loo = [(y[i] - RegressionSpline([2.0, 4.0]).fit(np.delete(x, i), np.delete(y, i)).predict(x[[i]])[0]) ** 2
           for i in range(len(x))]
    assert np.isclose(m.cv(), np.mean(loo))


# ---- Fourier: urutan kolom dan label ----

def test_fourier_kolom_dan_label_sejajar(data2):
    X, y = data2
    m = FourierSeries([2, 3], ["cos", "sincos"]).fit(X, y)
    ref = [np.ones(len(X))]
    for j, (J, b) in enumerate(zip(m.Js, m.bases)):
        ref.append(X[:, j])
        for k in range(1, J + 1):
            if b in ("cos", "sincos"):
                ref.append(np.cos(k * X[:, j]))
            if b in ("sin", "sincos"):
                ref.append(np.sin(k * X[:, j]))
    assert np.array_equal(m.X, np.column_stack(ref))
    assert len(m._labels()) == m.X.shape[1]
    assert m._labels()[:3] == ["intersep", "x1", "cos(1x1)"]


# ---- select_J: error harus menyebut penyebab sebenarnya ----

def test_select_J_pesan_error(data):
    x, y = data
    with pytest.raises(ValueError, match="basis harus"):
        FourierSeries.select_J(x, y, 3, basis="cosine")
    with pytest.raises(ValueError, match="sama panjang"):
        FourierSeries.select_J(x, y[:-1], 3)
    with pytest.raises(ValueError, match="data terlalu sedikit"):
        FourierSeries.select_J(x[:3], y[:3], 3)


def test_select_J_melewati_kombinasi_terlalu_besar(data):
    x, y = data
    m = FourierSeries.select_J(x[:12], y[:12], J_max=10)   # J=10 butuh 22 kolom > n=12; pencarian tetap harus selesai
    assert m.rank < 12 and m.Js[0] < 6


def test_select_J_memilih_basis_yang_benar(data2):
    X, y = data2   # y = cos(x1) + sin(2 x2)
    m = FourierSeries.select_J(X, y, [3, 3], basis=None)
    assert m.bases[0] in ("cos", "sincos")
    assert m.bases[1] in ("sin", "sincos")


# ---- fit yang gagal tidak meninggalkan model setengah jadi ----

@pytest.mark.parametrize("buat", [lambda: RegressionSpline([1, 2, 3, 4]), lambda: FourierSeries(5)])
def test_fit_gagal_lalu_belum_fit(buat, data):
    x, y = data
    m = buat().fit(x, y)   # sudah ter-fit, lalu fit ulang yang gagal tidak boleh meninggalkan model lama/setengah jadi
    with pytest.raises(ValueError):
        m.fit(x[:3], y[:3])   # 3 titik: rank basis >= n di kedua kelas
    for panggil in (lambda: m.predict(x), lambda: m.prediction_matrix(x), m.gcv):
        with pytest.raises(RuntimeError, match="fit"):
            panggil()


# ---- summary dan interval ----

@pytest.mark.parametrize("buat", CLASSES)
def test_summary_dan_predict_ci(buat, data, capsys):
    x, y = data
    m = buat().fit(x, y)
    s = m.summary()
    assert np.array_equal(s["beta"], m.beta) and len(s["t"]) == len(m._labels())
    sst = np.sum((y - y.mean()) ** 2)
    assert np.isclose(s["r2"], 1 - np.sum((y - m.fitted()) ** 2) / sst)
    fit, lo, hi = m.predict_ci(x[:5])
    assert np.allclose(fit, m.predict(x[:5])) and np.all(lo < fit) and np.all(fit < hi)


# ---- select_knots: jarak minimum ----

@pytest.mark.parametrize("metode", ["penuh", "greedy"])
def test_select_knots_menghormati_min_jarak(metode, data):
    x, y = data
    m = RegressionSpline.select_knots(x, y, 3, n_grid=12, metode=metode, min_jarak=0.15)
    assert np.diff(m.knots[0]).min() >= 0.15 * np.ptp(x) - 1e-9


def test_select_knots_argumen_buruk_dilaporkan_dulu(data):
    x, y = data
    with pytest.raises(ValueError, match="min_jarak"):
        RegressionSpline.select_knots(x[:15], y[:15], 3, min_jarak=2)
    with pytest.raises(ValueError, match="metode"):
        RegressionSpline.select_knots(x[:15], y[:15], 3, metode="x")


def test_knot_array_0d_diterima(data):
    x, y = data
    assert RegressionSpline(np.array(3.0)).fit(x, y).rank == 5
