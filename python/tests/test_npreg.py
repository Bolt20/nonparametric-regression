"""Tes npreg. Jalankan dari folder python/:  python -m pytest"""
import numpy as np
import pytest
from npreg import FourierSeries, KernelRegression, RegressionSpline
from npreg.kernel import _cek_kernel, epanechnikov, gaussian
from scipy.interpolate import make_lsq_spline
from statsmodels.nonparametric.kernel_regression import KernelReg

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


# ---- kernel ----

KERNELS = ["gaussian", "epanechnikov", "uniform", "triangular", "biweight", "triweight", "cosine"]


def _nw(x0, x, y, h, k):
    w = k((x0 - x) / h)
    return np.sum(w * y) / np.sum(w)


@pytest.mark.parametrize("nama", KERNELS)
def test_kernel_terintegrasi_ke_satu(nama):
    u = np.linspace(-8, 8, 160001)
    assert np.isclose(np.trapezoid(_cek_kernel(nama)(u), u), 1, atol=1e-3)


@pytest.mark.parametrize("nama", KERNELS)
def test_kernel_cocok_rumus_nadaraya_watson(nama, data):
    x, y = data
    xb = np.array([1.0, 2.5, 4.0])
    ref = [_nw(t, x, y, 0.8, _cek_kernel(nama)) for t in xb]
    assert np.allclose(KernelRegression(0.8, nama).fit(x, y).predict(xb), ref)


def test_kernel_cocok_dengan_statsmodels(data, data2):
    x, y = data
    m = KernelRegression(0.5).fit(x, y)
    assert np.allclose(m.fitted(), KernelReg(y, x, "c", reg_type="lc", bw=[0.5]).fit(x)[0])
    X, y = data2
    m = KernelRegression([0.5, 0.7]).fit(X, y)
    assert np.allclose(m.fitted(), KernelReg(y, X, "cc", reg_type="lc", bw=[0.5, 0.7]).fit(X)[0])


def test_kernel_berbeda_per_prediktor(data2):
    X, y = data2
    h = [0.6, 0.9]
    m = KernelRegression(h, ["gaussian", "epanechnikov"]).fit(X, y)
    ref = []
    for t in X[:4]:
        w = gaussian((t[0] - X[:, 0]) / h[0]) * epanechnikov((t[1] - X[:, 1]) / h[1])
        ref.append(np.sum(w * y) / np.sum(w))
    assert np.allclose(m.predict(X[:4]), ref)


@pytest.mark.parametrize("nama", KERNELS)
def test_kernel_baris_smoother_berjumlah_satu(nama, data):
    x, y = data
    S = KernelRegression(0.5, nama).fit(x, y).smoother_matrix()
    assert S.shape == (len(x), len(x)) and np.allclose(S.sum(axis=1), 1)


def test_kernel_cv_pintasan_sama_dengan_leave_one_out(data):
    x, y = data
    m = KernelRegression(0.4).fit(x, y)
    loo = [(y[i] - KernelRegression(0.4).fit(np.delete(x, i), np.delete(y, i)).predict(x[[i]])[0]) ** 2
           for i in range(len(x))]
    assert np.isclose(m.cv(), np.mean(loo))


def test_kernel_argumen_buruk(data):
    x, y = data
    with pytest.raises(ValueError, match="kernel harus"):
        KernelRegression(0.5, "abc").fit(x, y)
    for h in (0, -1):
        with pytest.raises(ValueError, match="h harus > 0"):
            KernelRegression(h).fit(x, y)
    with pytest.raises(ValueError, match="satu per prediktor"):
        KernelRegression([0.5, 0.5]).fit(x, y)
    with pytest.raises(ValueError, match="kolom"):
        KernelRegression(0.5).fit(x, y).predict(np.ones((3, 2)))


def test_kernel_titik_di_luar_jangkauan_kernel_terbatas(data):
    x, y = data
    m = KernelRegression(0.3, "epanechnikov").fit(x, y)
    with pytest.raises(ValueError, match="jangkauan kernel"):
        m.predict(np.array([1.0, 2.0, 100.0]))
    assert np.isfinite(KernelRegression(0.3, "gaussian").fit(x, y).predict(np.array([8.0]))).all()   # jauh dari data, tapi exp(-22) belum underflow


def test_kernel_fit_gagal_lalu_belum_fit(data):
    x, y = data
    m = KernelRegression(0.5).fit(x, y)
    with pytest.raises(ValueError):
        m.fit(x, y[:-1])
    for panggil in (lambda: m.predict(x), lambda: m.prediction_matrix(x), m.gcv):
        with pytest.raises(RuntimeError, match="fit"):
            panggil()


def test_kernel_rule_of_thumb(data):
    x, _ = data
    sd, iqr = np.std(x, ddof=1), np.subtract(*np.percentile(x, [75, 25])) / 1.34
    assert np.allclose(KernelRegression.rule_of_thumb(x), 0.9 * min(sd, iqr) * len(x) ** -0.2)
    ties = np.r_[np.zeros(20), 1.0, 2.0]   # IQR = 0: h tidak boleh jadi 0
    assert np.allclose(KernelRegression.rule_of_thumb(ties), 0.9 * np.std(ties, ddof=1) * len(ties) ** -0.2)


def test_select_h_memilih_gcv_terkecil(data):
    x, y = data
    grid = [0.05, 0.2, 0.5, 1.0, 3.0]
    m = KernelRegression.select_h(x, y, grid)
    assert m.h in grid
    assert np.isclose(m.gcv(), min(KernelRegression(h).fit(x, y).gcv() for h in grid))


def test_select_h_bawaan_dan_grid_kosong(data):
    x, y = data
    m = KernelRegression.select_h(x, y)
    assert m.hs.shape == (1,) and np.isfinite(m.gcv())
    with pytest.raises(ValueError, match="minimal satu nilai"):
        KernelRegression.select_h(x, y, [])


def test_select_h_dengan_pasangan_h_per_prediktor(data2):
    X, y = data2
    kernel = ["gaussian", "epanechnikov"]
    grid = [[0.3, 0.3], [0.3, 1.0], [1.0, 0.3], [1.0, 1.0]]
    m = KernelRegression.select_h(X, y, grid, kernel)
    assert m.hs.tolist() in grid and m.kernel == kernel
    assert np.isclose(m.gcv(), min(KernelRegression(h, kernel).fit(X, y).gcv() for h in grid))


def test_kernel_predict_ci(data, data2):
    x, y = data
    m = KernelRegression(0.5).fit(x, y)
    xb = np.linspace(0.5, 5.5, 20)
    fit, lo, hi = m.predict_ci(xb)
    assert np.allclose(fit, m.predict(xb)) and np.all(lo < fit) and np.all(fit < hi)
    _, lo90, hi90 = m.predict_ci(xb, alpha = 0.10)
    assert np.all(hi90 - lo90 < hi - lo)   # alpha lebih besar: pita lebih sempit
    X, y = data2
    fit, lo, hi = KernelRegression([0.5, 0.7], ["gaussian", "epanechnikov"]).fit(X, y).predict_ci(X[:10])
    assert fit.shape == lo.shape == hi.shape == (10,) and np.all(lo < fit) and np.all(fit < hi)


def test_kernel_rule_of_thumb_prediktor_konstan(data2):
    X, _ = data2
    with pytest.raises(ValueError, match="konstan"):
        KernelRegression.rule_of_thumb(np.column_stack([X[:, 0], np.ones(len(X))]))
