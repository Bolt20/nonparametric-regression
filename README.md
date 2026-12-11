# Nonparametric Regression from Scratch

From-scratch implementations of classical nonparametric regression estimators in **Python** and **R**, paired with **Jupyter notebooks** that derive and explain each method.

The goal is understanding, not speed: every estimator is written with plain linear algebra so the code reads like the formulas. Each implementation is then checked against an established library.

---

## The problem

We observe pairs $(x_1, y_1), \dots, (x_n, y_n)$ from the model

$$
y_i = m(x_i) + \varepsilon_i, \qquad \mathbb{E}[\varepsilon_i] = 0, \quad \operatorname{Var}(\varepsilon_i) = \sigma^2,
$$

and want to estimate the regression function $m(x) = \mathbb{E}[Y \mid X = x]$ **without assuming a parametric form** (such as a line or a polynomial). Instead we only assume $m$ is *smooth*. Every method below trades bias against variance through a single smoothing parameter.

## Methods

| Method | Estimator | Smoothing parameter | Chosen by | Reference check |
|---|---|---|---|---|
| Kernel (Nadaraya–Watson) | $\hat m(x) = \dfrac{\sum_i K_h(x - x_i)\, y_i}{\sum_i K_h(x - x_i)}$ | bandwidth $h$ | leave-one-out CV | `statsmodels` / `np` (R) |
| Local polynomial | $\hat m(x) = \hat\beta_0$, where $\hat\beta = \arg\min_\beta \sum_i \big(y_i - \sum_{j=0}^{p} \beta_j (x_i - x)^j\big)^2 K_h(x_i - x)$ | bandwidth $h$, degree $p$ | leave-one-out CV | `KernSmooth::locpoly` |
| Regression spline | least squares on a truncated power or B-spline basis with knots $\xi_1 < \dots < \xi_K$ | number / position of knots | CV / GCV | `scipy` / `splines::bs` |
| Smoothing spline | $\hat m = \arg\min_f \sum_i (y_i - f(x_i))^2 + \lambda \int f''(t)^2\, dt$ | penalty $\lambda$ | GCV | `scipy` / `smooth.spline` |
| Fourier series | $\hat m(x) = \hat\beta_0 + \sum_{j=1}^{J} \big[\hat a_j \cos(2\pi j x) + \hat b_j \sin(2\pi j x)\big]$ on $[0, 1]$ | number of terms $J$ | CV / GCV | least squares (`lm`) |

Smoothing parameters are selected with

$$
\mathrm{CV} = \frac{1}{n}\sum_{i=1}^{n}\big(y_i - \hat m_{-i}(x_i)\big)^2,
\qquad
\mathrm{GCV} = \frac{\frac{1}{n}\sum_{i=1}^{n}\big(y_i - \hat m(x_i)\big)^2}{\big(1 - \operatorname{tr}(S)/n\big)^2},
$$

where $\hat m_{-i}$ is fitted without observation $i$ and $S$ is the smoother matrix ($\hat{\mathbf y} = S\mathbf y$). All of these estimators are *linear smoothers*, which is what makes this shared framework possible.

## Repository layout

```
nonparametric-regression/
├── python/npreg/      # Python package: one class per estimator
├── R/                 # R6 classes: one file per estimator
│   └── rmd/           # R Markdown walkthroughs that call the R classes
├── notebooks/         # Jupyter walkthroughs that call the Python package
├── data/              # Simulated test functions shared by both languages
├── requirements.txt   # Python dependencies
├── .gitignore
└── README.md
```

## Design

Every estimator is a class, in both languages, with the same interface: `fit(x, y)`, `predict(x_new)`, `smoother_matrix()` (the matrix $S$ with $\hat{\mathbf y} = S\mathbf y$), plus `cv()` and `gcv()`, which are computed from $S$ in a shared base class. The smoothing parameter is a constructor argument. Python classes are used from Jupyter notebooks, R classes from R Markdown (`.Rmd`) files; the notebooks hold the theory and plots, not the estimator code.

## Roadmap

- [ ] **1. Foundations:** repo structure, shared simulated test functions (e.g. sine, Doppler), Jupyter setup for Python and R Markdown setup for R
- [ ] **2. Kernel & local polynomial:** Nadaraya–Watson, local linear, bandwidth selection by CV
- [ ] **3. Splines & Fourier series:** regression spline, smoothing spline with GCV, Fourier series estimator
- [ ] **4. Comparison:** simulation study of all methods (MSE, bias–variance trade-off) in one notebook

## Getting started

> Setup instructions will be added in step 1.

Planned requirements: Python 3.10+ with `numpy`, `scipy`, `matplotlib`, `statsmodels`, `jupyter`; R 4.x with `R6`, `rmarkdown` and `KernSmooth`.

## References

- Wasserman, L. (2006). *All of Nonparametric Statistics*. Springer. (Ch. 5: Nonparametric Regression)
- Fan, J., & Gijbels, I. (1996). *Local Polynomial Modelling and Its Applications*. Chapman & Hall.
- Wand, M. P., & Jones, M. C. (1995). *Kernel Smoothing*. Chapman & Hall.
- Eubank, R. L. (1999). *Nonparametric Regression and Spline Smoothing* (2nd ed.). Marcel Dekker.
- Green, P. J., & Silverman, B. W. (1994). *Nonparametric Regression and Generalized Linear Models: A Roughness Penalty Approach*. Chapman & Hall.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. (Ch. 5–6)

## Part of a series

This repo is the first part of **all-about-nonparametric**, a portfolio project covering nonparametric regression, nonparametric statistical tests, and nonparametric time series.
