"""npreg: from-scratch nonparametric regression estimators."""
from .base import BaseSmoother
from .fourier import FourierSeries
from .kernel import KernelRegression
from .regression_spline import RegressionSpline

__all__ = ["BaseSmoother", "FourierSeries", "KernelRegression", "RegressionSpline"]
