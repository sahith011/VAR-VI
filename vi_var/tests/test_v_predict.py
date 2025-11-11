"""
Unit tests for vi_var.v_predict module.
"""

import pytest
import numpy as np
import pandas as pd
from vi_var.v_predict import VaRPredictor
from vi_var.cavi import CAVI


class TestVaRPredictor:
    """Test cases for VaRPredictor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.random_state = 42
        np.random.seed(self.random_state)
        
        # Create sample CAVI model
        self.cavi = CAVI(n_components=3, random_state=self.random_state)
        self.cavi.set_hyperparameters()
        
        # Create sample data
        self.T = 100
        self.D = 2
        self.X = np.random.normal(0, 1, (self.T, self.D))
        
        # Create sample categories
        self.D_categories = [
            np.random.normal(0, 1, 30),
            np.random.normal(1, 1, 40),
            np.random.normal(-1, 1, 30)
        ]
        self.n_categories = [30, 40, 30]
        
        # Fit CAVI model
        self.cavi.fit(self.X, self.D_categories, self.n_categories, max_iter=20)
        
        # Create VaR predictor
        self.var_predictor = VaRPredictor(cavi_model=self.cavi)
        
        # Sample observation
        self.x_t = np.array([0.5, -0.3])
    
    def test_initialization(self):
        """Test VaRPredictor initialization."""
        # Test with CAVI model
        predictor1 = VaRPredictor(cavi_model=self.cavi)
        assert predictor1.cavi_model is not None
        assert predictor1.mu_hat is not None
        assert predictor1.R_hat is not None
        assert predictor1.alpha_hat is not None
        
        # Test without CAVI model
        predictor2 = VaRPredictor()
        assert predictor2.cavi_model is None
        assert predictor2.mu_hat is None
        assert predictor2.R_hat is None
        assert predictor2.alpha_hat is None
    
    def test_set_parameters(self):
        """Test setting parameters directly."""
        predictor = VaRPredictor()
        
        # Create sample parameters
        mu_hat = np.random.normal(0, 1, (3, 2))
        R_hat = np.array([np.eye(2) for _ in range(3)])
        alpha_hat = np.array([2.0, 3.0, 1.0])
        M = 1.5
        
        predictor.set_parameters(mu_hat, R_hat, alpha_hat, M)
        
        np.testing.assert_array_almost_equal(predictor.mu_hat, mu_hat)
        np.testing.assert_array_almost_equal(predictor.R_hat, R_hat)
        np.testing.assert_array_almost_equal(predictor.alpha_hat, alpha_hat)
        assert predictor.M == M
    
    def test_compute_q_pred(self):
        """Test q_pred computation (Equation 28)."""
        q_pred = self.var_predictor.compute_q_pred(self.x_t)
        
        assert len(q_pred) == 3  # Number of components
        assert np.allclose(np.sum(q_pred), 1.0)  # Probabilities sum to 1
        assert (q_pred >= 0).all()  # Probabilities are non-negative
        
        # Test with custom pi
        custom_pi = np.array([0.6, 0.3, 0.1])
        q_pred_custom = self.var_predictor.compute_q_pred(self.x_t, pi=custom_pi)
        
        assert len(q_pred_custom) == 3
        assert np.allclose(np.sum(q_pred_custom), 1.0)
        assert (q_pred_custom >= 0).all()
    
    def test_compute_p_dt(self):
        """Test p(dt) computation (Equation 29)."""
        q_pred = np.array([0.5, 0.3, 0.2])
        p_dt = self.var_predictor.compute_p_dt(q_pred)
        
        assert len(p_dt) == 3  # Number of categories
        assert np.allclose(np.sum(p_dt), 1.0)  # Probabilities sum to 1
        assert (p_dt >= 0).all()  # Probabilities are non-negative
    
    def test_assign_prob_to_hist_returns(self):
        """Test probability assignment to historical returns (Equation 30)."""
        p_dt = np.array([0.4, 0.4, 0.2])
        hist_returns = [
            np.random.normal(0, 1, 30),  # Category 0
            np.random.normal(1, 1, 40),  # Category 1
            np.random.normal(-1, 1, 30)  # Category 2
        ]
        n_categories = [30, 40, 30]
        
        prob_weights = self.var_predictor.assign_prob_to_hist_returns(
            p_dt, hist_returns, n_categories
        )
        
        assert len(prob_weights) == 100  # Total number of scenarios
        assert np.allclose(np.sum(prob_weights), 1.0)  # Weights sum to 1
        assert (prob_weights >= 0).all()  # Weights are non-negative
        
        # Check that weights within each category are equal
        start_idx = 0
        for j, (returns_j, n_j) in enumerate(zip(hist_returns, n_categories)):
            if n_j > 0:
                category_weights = prob_weights[start_idx:start_idx + n_j]
                expected_weight = p_dt[j] / n_j
                np.testing.assert_array_almost_equal(
                    category_weights, np.full(n_j, expected_weight)
                )
                start_idx += n_j
    
    def test_compute_empirical_var(self):
        """Test empirical VaR computation."""
        # Create sample data
        prob_weights = np.array([0.1, 0.2, 0.3, 0.4])
        all_returns = np.array([-2.0, -1.0, 0.0, 1.0])
        confidence_levels = [0.95, 0.99]
        
        var_results = self.var_predictor.compute_empirical_var(
            prob_weights, all_returns, confidence_levels
        )
        
        assert 0.95 in var_results
        assert 0.99 in var_results
        assert isinstance(var_results[0.95], float)
        assert isinstance(var_results[0.99], float)
        
        # 95% VaR should be more extreme than 99% VaR
        assert var_results[0.95] <= var_results[0.99]
    
    def test_compute_var(self):
        """Test complete VaR computation pipeline."""
        hist_returns = [
            np.random.normal(0, 1, 30),
            np.random.normal(1, 1, 40),
            np.random.normal(-1, 1, 30)
        ]
        n_categories = [30, 40, 30]
        confidence_levels = [0.95, 0.975]
        
        results = self.var_predictor.compute_var(
            self.x_t, hist_returns, n_categories, confidence_levels
        )
        
        assert 'q_pred' in results
        assert 'p_dt' in results
        assert 'prob_weights' in results
        assert 'var_results' in results
        assert 'all_returns' in results
        
        # Check q_pred
        assert len(results['q_pred']) == 3
        assert np.allclose(np.sum(results['q_pred']), 1.0)
        
        # Check p_dt
        assert len(results['p_dt']) == 3
        assert np.allclose(np.sum(results['p_dt']), 1.0)
        
        # Check prob_weights
        assert len(results['prob_weights']) == 100
        assert np.allclose(np.sum(results['prob_weights']), 1.0)
        
        # Check var_results
        assert 0.95 in results['var_results']
        assert 0.975 in results['var_results']
    
    def test_compute_standard_historical_var(self):
        """Test standard historical VaR computation."""
        hist_returns = np.random.normal(0, 1, 1000)
        confidence_levels = [0.95, 0.99]
        
        var_results = self.var_predictor.compute_standard_historical_var(
            hist_returns, confidence_levels
        )
        
        assert 0.95 in var_results
        assert 0.99 in var_results
        assert isinstance(var_results[0.95], float)
        assert isinstance(var_results[0.99], float)
    
    def test_compute_gaussian_var(self):
        """Test Gaussian parametric VaR computation."""
        hist_returns = np.random.normal(0, 1, 1000)
        confidence_levels = [0.95, 0.99]
        
        var_results = self.var_predictor.compute_gaussian_var(
            hist_returns, confidence_levels
        )
        
        assert 0.95 in var_results
        assert 0.99 in var_results
        assert isinstance(var_results[0.95], float)
        assert isinstance(var_results[0.99], float)
    
    def test_compare_var_methods(self):
        """Test comparison of different VaR methods."""
        hist_returns = [
            np.random.normal(0, 1, 30),
            np.random.normal(1, 1, 40),
            np.random.normal(-1, 1, 30)
        ]
        n_categories = [30, 40, 30]
        confidence_levels = [0.95, 0.975]
        
        comparison = self.var_predictor.compare_var_methods(
            self.x_t, hist_returns, n_categories, confidence_levels
        )
        
        assert 'vi_var' in comparison
        assert 'historical_var' in comparison
        assert 'gaussian_var' in comparison
        assert 'vi_details' in comparison
        
        # Check that all methods produce VaR values
        for method in ['vi_var', 'historical_var', 'gaussian_var']:
            assert 0.95 in comparison[method]
            assert 0.975 in comparison[method]
    
    def test_compute_multi_day_var(self):
        """Test multi-day VaR computation."""
        hist_returns = [
            np.random.normal(0, 1, 30),
            np.random.normal(1, 1, 40),
            np.random.normal(-1, 1, 30)
        ]
        n_categories = [30, 40, 30]
        confidence_levels = [0.95, 0.975]
        horizon = 10
        
        results = self.var_predictor.compute_multi_day_var(
            self.x_t, hist_returns, n_categories, horizon, confidence_levels
        )
        
        assert 'one_day_var' in results
        assert 'multi_day_var' in results
        assert 'horizon' in results
        assert 'scaling_factor' in results
        
        assert results['horizon'] == horizon
        assert results['scaling_factor'] == np.sqrt(horizon)
        
        # Check that multi-day VaR is scaled appropriately
        for alpha in confidence_levels:
            expected_multi_day = results['one_day_var'][alpha] * np.sqrt(horizon)
            assert abs(results['multi_day_var'][alpha] - expected_multi_day) < 1e-10
    
    def test_error_handling(self):
        """Test error handling."""
        predictor = VaRPredictor()
        
        # Test compute_q_pred without parameters
        with pytest.raises(ValueError):
            predictor.compute_q_pred(self.x_t)
        
        # Test compute_p_dt without parameters
        with pytest.raises(ValueError):
            predictor.compute_p_dt(np.array([0.5, 0.5]))
        
        # Test dimension mismatch
        p_dt = np.array([0.5, 0.5])
        hist_returns = [np.array([1, 2, 3])]
        n_categories = [3]
        
        with pytest.raises(ValueError):
            predictor.assign_prob_to_hist_returns(p_dt, hist_returns, [2])  # Wrong count
        
        # Test length mismatch
        prob_weights = np.array([0.5, 0.5])
        all_returns = np.array([1, 2, 3])
        
        with pytest.raises(ValueError):
            predictor.compute_empirical_var(prob_weights, all_returns)
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme values."""
        # Test with extreme observation
        x_extreme = np.array([1000, -1000])
        
        q_pred = self.var_predictor.compute_q_pred(x_extreme)
        assert len(q_pred) == 3
        assert np.allclose(np.sum(q_pred), 1.0)
        assert (q_pred >= 0).all()
        
        # Test with extreme returns
        hist_returns_extreme = [
            np.array([1000, -1000]),
            np.array([500, -500]),
            np.array([200, -200])
        ]
        n_categories_extreme = [2, 2, 2]
        
        results = self.var_predictor.compute_var(
            self.x_t, hist_returns_extreme, n_categories_extreme
        )
        
        assert 'var_results' in results
        assert not np.any(np.isnan(results['var_results'].values()))
        assert not np.any(np.isinf(results['var_results'].values()))
    
    def test_reproducibility(self):
        """Test that results are reproducible."""
        # Create two identical predictors
        predictor1 = VaRPredictor(cavi_model=self.cavi)
        predictor2 = VaRPredictor(cavi_model=self.cavi)
        
        # Compute results with both
        q_pred1 = predictor1.compute_q_pred(self.x_t)
        q_pred2 = predictor2.compute_q_pred(self.x_t)
        
        np.testing.assert_array_almost_equal(q_pred1, q_pred2)


if __name__ == '__main__':
    pytest.main([__file__])
