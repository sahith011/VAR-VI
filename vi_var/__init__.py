"""
VI-VAR: Portfolio Stress Testing and Value at Risk using Variational Inference

A Python package implementing portfolio stress testing and VaR calculations
using mixture models and variational inference (CAVI) as described in the paper
"PORTFOLIO STRESS TESTING AND VALUE AT RISK (VAR) — INCORPORATING CURRENT MARKET CONDITIONS".

Main modules:
- vi_var.data: Data loaders and synthetic data generation
- vi_var.cavi: CAVI implementation for mixture model (Algorithm 1)
- vi_var.v_predict: VaR prediction functions (q_pred, p(dt), weighted empirical VaR)
- vi_var.stress: Stress scenario pipeline and calculations
- vi_var.utils: Helper functions for preprocessing and visualization
- vi_var.tests: Unit tests for key routines
"""

__version__ = "1.0.0"
__author__ = "VI-VAR Implementation"

# Import main classes for easy access
from .cavi import CAVI
from .v_predict import VaRPredictor
from .stress import StressScenario
from .data import DataLoader, SyntheticDataGenerator

__all__ = [
    "CAVI",
    "VaRPredictor", 
    "StressScenario",
    "DataLoader",
    "SyntheticDataGenerator"
]
