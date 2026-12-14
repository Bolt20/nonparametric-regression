"""npreg: from-scratch nonparametric regression estimators."""
from .base import BaseSmoother
from .regression_spline import RegressionSpline
from .fourier import FourierSeries

__all__ = ["BaseSmoother", "RegressionSpline", "FourierSeries"]
