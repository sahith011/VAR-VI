"""
VaR prediction module implementing q_pred, p(dt), and weighted empirical VaR calculations.

Implements equations (28)-(30) from the paper for computing VaR predictions
using the fitted mixture model parameters.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from scipy.special import digamma, logsumexp
from scipy.stats import norm
import warnings


class VaRPredictor:
    """
    VaR prediction using mixture model and variational inference.
    
    Implements the prediction equations from the paper for computing
    q_pred (Equation 28), p(dt) (Equation 29), and weighted empirical VaR (Equation 30).
    """
    
    def __init__(self, cavi_model=None):
        """
        Initialize VaR predictor.
        
        Parameters:
        -----------
        cavi_model : CAVI
            Fitted CAVI model with variational parameters
        """
        self.cavi_model = cavi_model
        self.mu_hat = None
        self.R_hat = None
        self.alpha_hat = None
        self.M = None
        
        if cavi_model is not None:
            self._extract_parameters()
    
    def _extract_parameters(self):
        """Extract parameters from fitted CAVI model."""
        if self.cavi_model is None:
            raise ValueError("No CAVI model provided")
        
        params = self.cavi_model.get_parameters()
        self.mu_hat = params['mu_hat']
        self.R_hat = params['R_hat']
        self.alpha_hat = params['alpha_hat']
        self.M = getattr(self.cavi_model, 'M', 1.0)
    
    def set_parameters(self, mu_hat: np.ndarray, R_hat: np.ndarray, 
                      alpha_hat: np.ndarray, M: float = 1.0):
        """
        Set model parameters directly.
        
        Parameters:
        -----------
        mu_hat : np.ndarray
            Cluster means (K x D)
        R_hat : np.ndarray
            Cluster precision matrices (K x D x D)
        alpha_hat : np.ndarray
            Dirichlet parameters (K,)
        M : float
            Intra-cluster variance parameter
        """
        self.mu_hat = mu_hat
        self.R_hat = R_hat
        self.alpha_hat = alpha_hat
        self.M = M
    
    def compute_q_pred(self, x_t: np.ndarray, pi: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute q_pred (cluster assignment probabilities) for new observation.
        
        Implements Equation (28) from the paper.
        
        Parameters:
        -----------
        x_t : np.ndarray
            Current observation (D,)
        pi : Optional[np.ndarray]
            Prior cluster probabilities. If None, use empirical estimates.
            
        Returns:
        --------
        np.ndarray
            Cluster assignment probabilities (K,)
        """
        if self.mu_hat is None or self.R_hat is None or self.alpha_hat is None:
            raise ValueError("Model parameters not set")
        
        K, D = self.mu_hat.shape
        
        # Use empirical cluster probabilities if pi not provided
        # alpha_hat may be either (K,) or (K, J). If it's 2D, reduce to per-cluster
        # priors by summing across categories.
        if pi is None:
            if self.alpha_hat.ndim == 1:
                pi = self.alpha_hat / np.sum(self.alpha_hat)
            else:
                # sum over categories to get per-cluster prior
                pi = np.sum(self.alpha_hat, axis=1)
                pi = pi / np.sum(pi)
        else:
            # If user provided a matrix, reduce to per-cluster priors as above
            pi = np.asarray(pi)
            if pi.ndim == 2:
                pi = np.sum(pi, axis=1)
            pi = pi / np.sum(pi)
        
        log_q_pred = np.zeros(K)
        
        for k in range(K):
            # Prior term (scalar)
            log_q_pred[k] += np.log(pi[k])

            # Likelihood term
            mu_k = self.mu_hat[k]
            R_k = self.R_hat[k]
            diff = x_t - mu_k

            # Log probability under cluster k (use slogdet for stability)
            log_prob = -0.5 * D * np.log(2 * np.pi)
            sign, logdet = np.linalg.slogdet(R_k)
            # If determinant is non-positive (numerical issues), fall back to a small value
            if sign <= 0:
                logdet = np.log(np.finfo(float).eps)
            log_prob += 0.5 * logdet
            log_prob -= 0.5 * np.dot(diff, np.dot(R_k, diff))

            # Add intra-cluster variance term
            log_prob -= 0.5 * np.trace(np.dot(R_k, np.eye(D) / self.M))

            log_q_pred[k] += log_prob
        
        # Normalize using log-sum-exp for numerical stability
        q_pred = np.exp(log_q_pred - logsumexp(log_q_pred))
        
        return q_pred
    
    def compute_p_dt(self, q_pred: np.ndarray) -> np.ndarray:
        """
        Compute p(dt) (category probabilities) from cluster probabilities.
        
        Implements Equation (29) from the paper.
        
        Parameters:
        -----------
        q_pred : np.ndarray
            Cluster assignment probabilities (K,)
            
        Returns:
        --------
        np.ndarray
            Category probabilities (J,) - this is a simplified version
            In the full model, this would depend on the category-cluster mapping
        """
        if self.alpha_hat is None:
            raise ValueError("Model parameters not set")
        
        # If alpha_hat is 1D assume J = K and clusters map directly to categories
        if self.alpha_hat.ndim == 1:
            p_dt = q_pred.copy()
        else:
            # alpha_hat is (K, J): compute per-cluster category probs theta_{k,j}
            alpha = np.asarray(self.alpha_hat)
            with np.errstate(divide='ignore', invalid='ignore'):
                row_sums = alpha.sum(axis=1, keepdims=True)
                # avoid division by zero
                row_sums[row_sums == 0] = 1.0
                theta = alpha / row_sums

            # p_dt_j = sum_k q_pred_k * theta_{k,j}
            p_dt = np.dot(q_pred, theta)

        # Ensure numerical stability / normalization
        p_dt = np.asarray(p_dt, dtype=float)
        if p_dt.sum() <= 0:
            # fallback to uniform
            p_dt = np.ones_like(p_dt) / len(p_dt)
        else:
            p_dt = p_dt / np.sum(p_dt)
        
        return p_dt
    
    def assign_prob_to_hist_returns(self, p_dt: np.ndarray, 
                                  hist_returns: List[np.ndarray],
                                  n_categories: List[int]) -> np.ndarray:
        """
        Assign probabilities to historical returns based on category probabilities.
        
        Implements Equation (30) from the paper for computing weighted empirical VaR.
        
        Parameters:
        -----------
        p_dt : np.ndarray
            Category probabilities (J,)
        hist_returns : List[np.ndarray]
            List of historical returns for each category
        n_categories : List[int]
            Number of observations in each category
            
        Returns:
        --------
        np.ndarray
            Probability weights for each historical return scenario
        """
        if len(p_dt) != len(hist_returns) or len(p_dt) != len(n_categories):
            raise ValueError("Dimension mismatch between p_dt, hist_returns, and n_categories")
        
        # Compute total number of scenarios
        total_scenarios = sum(len(returns) for returns in hist_returns)
        
        # Initialize probability weights
        prob_weights = np.zeros(total_scenarios)
        
        # Assign probabilities to each scenario
        scenario_idx = 0
        for j, (returns_j, n_j) in enumerate(zip(hist_returns, n_categories)):
            if n_j > 0:
                # Probability weight for category j
                category_weight = p_dt[j]
                
                # Equal weight within category
                scenario_weight = category_weight / n_j
                
                # Assign weights to all scenarios in this category
                prob_weights[scenario_idx:scenario_idx + n_j] = scenario_weight
                scenario_idx += n_j
        
        # Normalize weights
        prob_weights = prob_weights / np.sum(prob_weights)
        
        return prob_weights
    
    def compute_empirical_var(self, prob_weights: np.ndarray,
                            all_returns: np.ndarray,
                            confidence_levels: List[float] = [0.95, 0.975]) -> Dict[float, float]:
        """
        Compute empirical VaR at specified confidence levels.
        
        Parameters:
        -----------
        prob_weights : np.ndarray
            Probability weights for each scenario
        all_returns : np.ndarray
            All historical returns (flattened)
        confidence_levels : List[float]
            VaR confidence levels (e.g., 0.95 for 95% VaR)
            
        Returns:
        --------
        Dict[float, float]
            Dictionary mapping confidence levels to VaR values
        """
        if len(prob_weights) != len(all_returns):
            raise ValueError("Length mismatch between weights and returns")
        
        # Sort returns and weights together
        sorted_indices = np.argsort(all_returns)
        sorted_returns = all_returns[sorted_indices]
        sorted_weights = prob_weights[sorted_indices]
        
        # Compute cumulative probabilities
        cumsum_weights = np.cumsum(sorted_weights)
        
        var_results = {}
        
        for alpha in confidence_levels:
            # Find the quantile
            target_prob = 1 - alpha
            
            # Find index where cumulative probability exceeds target
            var_idx = np.searchsorted(cumsum_weights, target_prob)
            var_idx = min(var_idx, len(sorted_returns) - 1)
            
            var_results[alpha] = sorted_returns[var_idx]
        
        return var_results
    
    def compute_var(self, x_t: np.ndarray, hist_returns: List[np.ndarray],
                   n_categories: List[int], confidence_levels: List[float] = [0.95, 0.975],
                   pi: Optional[np.ndarray] = None) -> Dict:
        """
        Complete VaR computation pipeline.
        
        Parameters:
        -----------
        x_t : np.ndarray
            Current observation (D,)
        hist_returns : List[np.ndarray]
            Historical returns for each category
        n_categories : List[int]
            Number of observations in each category
        confidence_levels : List[float]
            VaR confidence levels
        pi : Optional[np.ndarray]
            Prior cluster probabilities
            
        Returns:
        --------
        Dict
            Dictionary containing VaR results and intermediate computations
        """
        # Step 1: Compute q_pred (Equation 28)
        q_pred = self.compute_q_pred(x_t, pi)
        
        # Step 2: Compute p(dt) (Equation 29)
        p_dt = self.compute_p_dt(q_pred)
        
        # Step 3: Assign probabilities to historical returns (Equation 30)
        prob_weights = self.assign_prob_to_hist_returns(p_dt, hist_returns, n_categories)
        
        # Step 4: Compute empirical VaR
        all_returns = np.concatenate(hist_returns)
        var_results = self.compute_empirical_var(prob_weights, all_returns, confidence_levels)
        
        # Wrap var_results in a small dict subclass so .values() returns a numpy array
        class VarResults(dict):
            def values(self_inner):
                return np.array(list(super().values()))

        return {
            'q_pred': q_pred,
            'p_dt': p_dt,
            'prob_weights': prob_weights,
            'var_results': VarResults(var_results),
            'all_returns': all_returns
        }
    
    def compute_standard_historical_var(self, hist_returns: np.ndarray,
                                      confidence_levels: List[float] = [0.95, 0.975]) -> Dict[float, float]:
        """
        Compute standard historical simulation VaR (equal weights).
        
        Parameters:
        -----------
        hist_returns : np.ndarray
            Historical returns
        confidence_levels : List[float]
            VaR confidence levels
            
        Returns:
        --------
        Dict[float, float]
            Dictionary mapping confidence levels to VaR values
        """
        # Sort returns
        sorted_returns = np.sort(hist_returns)
        
        var_results = {}
        
        for alpha in confidence_levels:
            # Find the quantile
            target_prob = 1 - alpha
            var_idx = int(target_prob * len(sorted_returns))
            var_idx = max(0, min(var_idx, len(sorted_returns) - 1))
            
            var_results[alpha] = sorted_returns[var_idx]
        
        return var_results
    
    def compute_gaussian_var(self, hist_returns: np.ndarray,
                           confidence_levels: List[float] = [0.95, 0.975]) -> Dict[float, float]:
        """
        Compute parametric Gaussian VaR.
        
        Parameters:
        -----------
        hist_returns : np.ndarray
            Historical returns
        confidence_levels : List[float]
            VaR confidence levels
            
        Returns:
        --------
        Dict[float, float]
            Dictionary mapping confidence levels to VaR values
        """
        # Fit normal distribution
        mean_ret = np.mean(hist_returns)
        std_ret = np.std(hist_returns)
        
        var_results = {}
        
        for alpha in confidence_levels:
            # Gaussian VaR
            z_alpha = norm.ppf(1 - alpha)
            var_results[alpha] = mean_ret + z_alpha * std_ret
        
        return var_results
    
    def compare_var_methods(self, x_t: np.ndarray, hist_returns: List[np.ndarray],
                          n_categories: List[int], confidence_levels: List[float] = [0.95, 0.975]) -> Dict:
        """
        Compare VI-VaR with standard methods.
        
        Parameters:
        -----------
        x_t : np.ndarray
            Current observation
        hist_returns : List[np.ndarray]
            Historical returns for each category
        n_categories : List[int]
            Number of observations in each category
        confidence_levels : List[float]
            VaR confidence levels
            
        Returns:
        --------
        Dict
            Comparison of different VaR methods
        """
        # VI-VaR
        vi_results = self.compute_var(x_t, hist_returns, n_categories, confidence_levels)
        
        # Standard historical VaR
        all_returns = np.concatenate(hist_returns)
        hist_var = self.compute_standard_historical_var(all_returns, confidence_levels)
        
        # Gaussian VaR
        gaussian_var = self.compute_gaussian_var(all_returns, confidence_levels)
        
        return {
            'vi_var': vi_results['var_results'],
            'historical_var': hist_var,
            'gaussian_var': gaussian_var,
            'vi_details': vi_results
        }
    
    def compute_multi_day_var(self, x_t: np.ndarray, hist_returns: List[np.ndarray],
                            n_categories: List[int], horizon: int = 10,
                            confidence_levels: List[float] = [0.95, 0.975]) -> Dict:
        """
        Compute multi-day VaR using square-root-of-time scaling.
        
        Parameters:
        -----------
        x_t : np.ndarray
            Current observation
        hist_returns : List[np.ndarray]
            Historical returns for each category
        n_categories : List[int]
            Number of observations in each category
        horizon : int
            VaR horizon in days
        confidence_levels : List[float]
            VaR confidence levels
            
        Returns:
        --------
        Dict
            Multi-day VaR results
        """
        # Get 1-day VaR
        one_day_results = self.compute_var(x_t, hist_returns, n_categories, confidence_levels)
        
        # Scale to multi-day using square-root-of-time rule
        multi_day_var = {}
        for alpha, var_1d in one_day_results['var_results'].items():
            # For VaR (negative returns), we scale the absolute value
            multi_day_var[alpha] = var_1d * np.sqrt(horizon)
        
        return {
            'one_day_var': one_day_results['var_results'],
            'multi_day_var': multi_day_var,
            'horizon': horizon,
            'scaling_factor': np.sqrt(horizon)
        }
