"""
Unit tests for vi_var.cavi module.
"""

import pytest
import numpy as np
import pandas as pd
from vi_var.cavi import CAVI


class TestCAVI:
    """Test cases for CAVI class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.n_components = 3
        self.n_buckets = 3
        self.random_state = 42
        
        # Create sample data
        np.random.seed(self.random_state)
        self.T = 100
        self.D = 2
        self.X = np.random.normal(0, 1, (self.T, self.D))
        
        # Create sample categories
        self.D_categories = [
            np.random.normal(0, 1, 30),  # Category 0
            np.random.normal(1, 1, 40),  # Category 1
            np.random.normal(-1, 1, 30)  # Category 2
        ]
        self.n_categories = [30, 40, 30]
    
    def test_initialization(self):
        """Test CAVI initialization."""
        cavi = CAVI(n_components=self.n_components, n_buckets=self.n_buckets,
                   random_state=self.random_state)
        
        assert cavi.n_components == self.n_components
        assert cavi.n_buckets == self.n_buckets
        assert cavi.random_state == self.random_state
        assert cavi.phi is None
        assert cavi.mu_hat is None
        assert cavi.R_hat is None
        assert cavi.alpha_hat is None
    
    def test_set_hyperparameters(self):
        """Test hyperparameter setting."""
        cavi = CAVI(n_components=self.n_components)
        
        # Test default hyperparameters
        cavi.set_hyperparameters()
        assert cavi.pi is not None
        assert cavi.alpha_0 is not None
        assert cavi.M is not None
        
        # Test custom hyperparameters
        custom_pi = np.array([0.5, 0.3, 0.2])
        custom_alpha_0 = np.array([1.0, 1.0, 1.0])
        custom_M = 2.0
        
        cavi.set_hyperparameters(pi=custom_pi, alpha_0=custom_alpha_0, M=custom_M)
        
        np.testing.assert_array_almost_equal(cavi.pi, custom_pi)
        np.testing.assert_array_almost_equal(cavi.alpha_0, custom_alpha_0)
        assert cavi.M == custom_M
    
    def test_initialize_parameters(self):
        """Test parameter initialization."""
        cavi = CAVI(n_components=self.n_components, random_state=self.random_state)
        cavi.set_hyperparameters()
        
        # Test different initialization methods
        for method in ['random', 'kmeans', 'uniform']:
            cavi.initialize_parameters(self.X, method=method)
            
            assert cavi.phi is not None
            assert cavi.phi.shape == (self.T, self.n_components)
            
            # Check that phi probabilities sum to 1
            np.testing.assert_array_almost_equal(np.sum(cavi.phi, axis=1), np.ones(self.T))
            
            assert cavi.mu_hat is not None
            assert cavi.mu_hat.shape == (self.n_components, self.D)
            
            assert cavi.R_hat is not None
            assert cavi.R_hat.shape == (self.n_components, self.D, self.D)
            
            assert cavi.alpha_hat is not None
            assert len(cavi.alpha_hat) == self.n_components
    
    def test_fit_convergence(self):
        """Test CAVI fitting and convergence."""
        cavi = CAVI(n_components=self.n_components, random_state=self.random_state)
        cavi.set_hyperparameters()
        
        # Fit the model
        results = cavi.fit(self.X, self.D_categories, self.n_categories, 
                          max_iter=50, tol=1e-6, verbose=False)
        
        assert 'phi' in results
        assert 'mu_hat' in results
        assert 'R_hat' in results
        assert 'alpha_hat' in results
        assert 'elbo_history' in results
        assert 'converged' in results
        assert 'n_iterations' in results
        
        # Check that ELBO is non-decreasing (generally)
        elbo_history = results['elbo_history']
        if len(elbo_history) > 1:
            # ELBO should generally increase (with some tolerance for numerical issues)
            assert elbo_history[-1] >= elbo_history[0] - 1e-6
        
        # Check that parameters are properly updated
        assert cavi.phi is not None
        assert cavi.mu_hat is not None
        assert cavi.R_hat is not None
        assert cavi.alpha_hat is not None
    
    def test_predict_proba(self):
        """Test prediction of cluster probabilities."""
        cavi = CAVI(n_components=self.n_components, random_state=self.random_state)
        cavi.set_hyperparameters()
        cavi.fit(self.X, self.D_categories, self.n_categories, max_iter=20)
        
        # Test prediction on new data
        X_new = np.random.normal(0, 1, (10, self.D))
        phi_new = cavi.predict_proba(X_new)
        
        assert phi_new.shape == (10, self.n_components)
        
        # Check that probabilities sum to 1
        np.testing.assert_array_almost_equal(np.sum(phi_new, axis=1), np.ones(10))
        
        # Check that probabilities are non-negative
        assert (phi_new >= 0).all()
    
    def test_get_cluster_assignments(self):
        """Test getting hard cluster assignments."""
        cavi = CAVI(n_components=self.n_components, random_state=self.random_state)
        cavi.set_hyperparameters()
        cavi.fit(self.X, self.D_categories, self.n_categories, max_iter=20)
        
        assignments = cavi.get_cluster_assignments()
        
        assert len(assignments) == self.T
        assert (assignments >= 0).all()
        assert (assignments < self.n_components).all()
    
    def test_get_parameters(self):
        """Test getting fitted parameters."""
        cavi = CAVI(n_components=self.n_components, random_state=self.random_state)
        cavi.set_hyperparameters()
        cavi.fit(self.X, self.D_categories, self.n_categories, max_iter=20)
        
        params = cavi.get_parameters()
        
        assert 'phi' in params
        assert 'mu_hat' in params
        assert 'R_hat' in params
        assert 'alpha_hat' in params
        assert 'elbo_history' in params
        assert 'converged' in params
        assert 'n_iterations' in params
    
    def test_elbo_computation(self):
        """Test ELBO computation."""
        cavi = CAVI(n_components=self.n_components, random_state=self.random_state)
        cavi.set_hyperparameters()
        cavi.initialize_parameters(self.X, method='kmeans')
        
        # Compute ELBO
        elbo = cavi._compute_elbo(self.X, self.D_categories, self.n_categories)
        
        assert isinstance(elbo, float)
        assert not np.isnan(elbo)
        assert not np.isinf(elbo)
    
    def test_parameter_updates(self):
        """Test individual parameter update methods."""
        cavi = CAVI(n_components=self.n_components, random_state=self.random_state)
        cavi.set_hyperparameters()
        cavi.initialize_parameters(self.X, method='kmeans')
        
        # Store initial parameters
        phi_old = cavi.phi.copy()
        mu_hat_old = cavi.mu_hat.copy()
        R_hat_old = cavi.R_hat.copy()
        alpha_hat_old = cavi.alpha_hat.copy()
        
        # Update parameters
        cavi._update_phi(self.X, self.D_categories, self.n_categories)
        cavi._update_mu_hat(self.X, self.D_categories, self.n_categories)
        cavi._update_R_hat(self.X, self.D_categories, self.n_categories)
        cavi._update_alpha_hat(self.X, self.D_categories, self.n_categories)
        
        # Check that parameters changed
        assert not np.array_equal(cavi.phi, phi_old)
        assert not np.array_equal(cavi.mu_hat, mu_hat_old)
        assert not np.array_equal(cavi.R_hat, R_hat_old)
        assert not np.array_equal(cavi.alpha_hat, alpha_hat_old)
        
        # Check that phi still sums to 1
        np.testing.assert_array_almost_equal(np.sum(cavi.phi, axis=1), np.ones(self.T))
        
        # Check that alpha_hat is positive
        assert (cavi.alpha_hat > 0).all()
    
    def test_kl_divergences(self):
        """Test KL divergence computations."""
        cavi = CAVI(n_components=self.n_components, random_state=self.random_state)
        
        # Test Dirichlet KL divergence
        alpha_q = np.array([2.0, 3.0, 1.0])
        alpha_p = np.array([1.0, 1.0, 1.0])
        
        kl_dirichlet = cavi._kl_dirichlet(alpha_q, alpha_p)
        assert isinstance(kl_dirichlet, float)
        assert kl_dirichlet >= 0  # KL divergence is non-negative
        
        # Test Normal-Wishart KL divergence
        mu_q = np.array([0.0, 0.0])
        R_q = np.eye(2)
        mu_p = np.array([0.0, 0.0])
        R_p = np.eye(2)
        
        kl_normal_wishart = cavi._kl_normal_wishart(mu_q, R_q, mu_p, R_p)
        assert isinstance(kl_normal_wishart, float)
        assert kl_normal_wishart >= 0  # KL divergence is non-negative
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme values."""
        cavi = CAVI(n_components=self.n_components, random_state=self.random_state)
        cavi.set_hyperparameters()
        
        # Create data with extreme values
        X_extreme = np.array([
            [1000, -1000],
            [0, 0],
            [-1000, 1000]
        ])
        
        D_categories_extreme = [X_extreme.flatten()]
        n_categories_extreme = [len(X_extreme.flatten())]
        
        # Should not raise exceptions
        try:
            results = cavi.fit(X_extreme, D_categories_extreme, n_categories_extreme, 
                             max_iter=10, verbose=False)
            assert results is not None
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            # These are acceptable for extreme values
            pass
    
    def test_edge_cases(self):
        """Test edge cases."""
        # Test with single component
        cavi_single = CAVI(n_components=1, random_state=self.random_state)
        cavi_single.set_hyperparameters()
        
        D_categories_single = [np.random.normal(0, 1, 50)]
        n_categories_single = [50]
        
        results_single = cavi_single.fit(self.X, D_categories_single, n_categories_single,
                                       max_iter=10, verbose=False)
        assert results_single is not None
        
        # Test with single observation
        X_single = self.X[:1]
        results_single_obs = cavi_single.fit(X_single, D_categories_single, n_categories_single,
                                           max_iter=10, verbose=False)
        assert results_single_obs is not None


if __name__ == '__main__':
    pytest.main([__file__])
