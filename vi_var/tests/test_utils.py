"""
Unit tests for vi_var.utils module.
"""

import pytest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from vi_var.utils import (
    z_score_data, create_buckets, rolling_window, compute_correlation_matrix,
    detect_regime_changes, plot_var_comparison, plot_cluster_assignments,
    plot_elbo_convergence, plot_stress_scenarios, compute_var_metrics,
    save_results, load_results
)


class TestDataPreprocessing:
    """Test cases for data preprocessing functions."""
    
    def test_z_score_data(self):
        """Test z-score standardization."""
        # Test 1D array
        data_1d = np.array([1, 2, 3, 4, 5])
        z_scored = z_score_data(data_1d)
        
        assert len(z_scored) == len(data_1d)
        assert np.allclose(np.mean(z_scored), 0.0, atol=1e-10)
        assert np.allclose(np.std(z_scored), 1.0, atol=1e-10)
        
        # Test 2D array
        data_2d = np.random.normal(0, 1, (10, 3))
        z_scored_2d = z_score_data(data_2d, axis=0)
        
        assert z_scored_2d.shape == data_2d.shape
        assert np.allclose(np.mean(z_scored_2d, axis=0), 0.0, atol=1e-10)
        assert np.allclose(np.std(z_scored_2d, axis=0), 1.0, atol=1e-10)
    
    def test_create_buckets(self):
        """Test bucket creation."""
        data = np.random.normal(0, 1, 100)
        
        # Test quantile method
        assignments, boundaries = create_buckets(data, n_buckets=3, method='quantile')
        
        assert len(assignments) == len(data)
        assert len(boundaries) == 4  # n_buckets + 1
        assert all(0 <= assignment < 3 for assignment in assignments)
        
        # Test equal width method
        assignments_ew, boundaries_ew = create_buckets(data, n_buckets=3, method='equal_width')
        
        assert len(assignments_ew) == len(data)
        assert len(boundaries_ew) == 4
        assert all(0 <= assignment < 3 for assignment in assignments_ew)
        
        # Test kmeans method
        assignments_kmeans, boundaries_kmeans = create_buckets(data, n_buckets=3, method='kmeans')
        
        assert len(assignments_kmeans) == len(data)
        assert len(boundaries_kmeans) == 4
        assert all(0 <= assignment < 3 for assignment in assignments_kmeans)
    
    def test_rolling_window(self):
        """Test rolling window creation."""
        data = np.arange(10)
        window_size = 3
        step_size = 2
        
        windows = rolling_window(data, window_size, step_size)
        
        assert windows.shape[1] == window_size
        assert len(windows) == 4  # (10 - 3) // 2 + 1
        
        # Check first and last windows
        np.testing.assert_array_equal(windows[0], [0, 1, 2])
        np.testing.assert_array_equal(windows[-1], [6, 7, 8])
    
    def test_compute_correlation_matrix(self):
        """Test correlation matrix computation."""
        # Create sample data
        data = pd.DataFrame({
            'A': np.random.normal(0, 1, 100),
            'B': np.random.normal(0, 1, 100),
            'C': np.random.normal(0, 1, 100)
        })
        
        # Test Pearson correlation
        corr_pearson = compute_correlation_matrix(data, method='pearson')
        
        assert isinstance(corr_pearson, pd.DataFrame)
        assert corr_pearson.shape == (3, 3)
        assert np.allclose(corr_pearson.values, corr_pearson.values.T)  # Symmetric
        
        # Test Spearman correlation
        corr_spearman = compute_correlation_matrix(data, method='spearman')
        
        assert isinstance(corr_spearman, pd.DataFrame)
        assert corr_spearman.shape == (3, 3)
    
    def test_detect_regime_changes(self):
        """Test regime change detection."""
        # Create data with regime changes
        np.random.seed(42)
        n = 200
        data = np.concatenate([
            np.random.normal(0, 1, n//2),      # First regime
            np.random.normal(5, 2, n//2)       # Second regime
        ])
        
        changes = detect_regime_changes(data, window_size=20, threshold=1.0)
        
        assert isinstance(changes, list)
        assert len(changes) > 0  # Should detect the regime change
        
        # Check that changes are within valid range
        assert all(0 <= change < len(data) for change in changes)


class TestVisualization:
    """Test cases for visualization functions."""
    
    def test_plot_var_comparison(self):
        """Test VaR comparison plotting."""
        # Create sample data
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        var_results = {
            'VI-VaR': {'var_results': np.random.normal(-2, 0.5, 100)},
            'Historical': {'var_results': np.random.normal(-2.2, 0.3, 100)},
            'Gaussian': {'var_results': np.random.normal(-1.8, 0.4, 100)}
        }
        var_results['actual_returns'] = np.random.normal(-1, 1, 100)
        
        fig = plot_var_comparison(var_results, dates)
        
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 4  # 2x2 subplot layout
        
        plt.close(fig)
    
    def test_plot_cluster_assignments(self):
        """Test cluster assignment plotting."""
        # Create sample phi matrix
        T = 100
        K = 3
        phi = np.random.dirichlet(np.ones(K), T)
        
        dates = pd.date_range('2020-01-01', periods=T, freq='D')
        
        fig = plot_cluster_assignments(phi, dates)
        
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 1
        
        plt.close(fig)
    
    def test_plot_elbo_convergence(self):
        """Test ELBO convergence plotting."""
        elbo_history = np.random.uniform(0, 100, 50)
        elbo_history = np.sort(elbo_history)  # Make it generally increasing
        
        fig = plot_elbo_convergence(elbo_history)
        
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 1
        
        plt.close(fig)
    
    def test_plot_stress_scenarios(self):
        """Test stress scenario plotting."""
        # Create sample data
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        market_data = pd.DataFrame({
            'date': dates,
            'sp500': np.random.normal(0, 1, 100),
            'treasury': np.random.normal(2.5, 0.5, 100),
            'vix': np.random.uniform(10, 50, 100)
        })
        
        scenarios = {
            'loss_data': pd.DataFrame({
                'date': dates,
                'loss': np.random.normal(0, 2, 100)
            }),
            'category_stats': {
                0: {'mean': -1.0, 'std': 1.0},
                1: {'mean': 0.0, 'std': 1.5},
                2: {'mean': 1.0, 'std': 0.8}
            },
            'scenario_shocks': np.array([0.1, -0.05, 5.0]),
            'risk_factor_names': ['SP500', 'Treasury', 'VIX']
        }
        
        fig = plot_stress_scenarios(scenarios, market_data)
        
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 4  # 2x2 subplot layout
        
        plt.close(fig)


class TestVaRMetrics:
    """Test cases for VaR metrics computation."""
    
    def test_compute_var_metrics(self):
        """Test VaR metrics computation."""
        # Create sample data
        actual_returns = np.random.normal(-1, 2, 1000)
        var_forecasts = np.random.normal(-2, 0.5, 1000)
        confidence_level = 0.95
        
        metrics = compute_var_metrics(actual_returns, var_forecasts, confidence_level)
        
        assert 'exceedance_rate' in metrics
        assert 'expected_rate' in metrics
        assert 'kupiec_statistic' in metrics
        assert 'kupiec_p_value' in metrics
        assert 'christoffersen_statistic' in metrics
        assert 'christoffersen_p_value' in metrics
        assert 'n_exceedances' in metrics
        assert 'n_total' in metrics
        
        # Check that metrics are reasonable
        assert 0 <= metrics['exceedance_rate'] <= 1
        assert metrics['expected_rate'] == 1 - confidence_level
        assert metrics['n_exceedances'] >= 0
        assert metrics['n_total'] == len(actual_returns)
        assert 0 <= metrics['kupiec_p_value'] <= 1
        assert 0 <= metrics['christoffersen_p_value'] <= 1


class TestFileIO:
    """Test cases for file I/O functions."""
    
    def test_save_load_csv(self):
        """Test CSV save/load functionality."""
        # Create sample data
        data = pd.DataFrame({
            'A': [1, 2, 3, 4, 5],
            'B': [0.1, 0.2, 0.3, 0.4, 0.5]
        })
        
        filename = 'test_data.csv'
        
        try:
            # Save data
            save_results(data, filename, format='csv')
            
            # Load data
            loaded_data = load_results(filename, format='csv')
            
            assert isinstance(loaded_data, pd.DataFrame)
            assert loaded_data.equals(data)
            
        finally:
            import os
            if os.path.exists(filename):
                os.remove(filename)
    
    def test_save_load_json(self):
        """Test JSON save/load functionality."""
        # Create sample data
        data = {
            'array': np.array([1, 2, 3, 4, 5]),
            'scalar': 42,
            'nested': {
                'inner_array': np.array([0.1, 0.2, 0.3]),
                'inner_scalar': 3.14
            }
        }
        
        filename = 'test_data.json'
        
        try:
            # Save data
            save_results(data, filename, format='json')
            
            # Load data
            loaded_data = load_results(filename, format='json')
            
            assert isinstance(loaded_data, dict)
            assert 'array' in loaded_data
            assert 'scalar' in loaded_data
            assert 'nested' in loaded_data
            
            # Check that arrays were converted to lists
            assert isinstance(loaded_data['array'], list)
            assert isinstance(loaded_data['nested']['inner_array'], list)
            
        finally:
            import os
            if os.path.exists(filename):
                os.remove(filename)
    
    def test_save_load_pickle(self):
        """Test pickle save/load functionality."""
        # Create sample data with numpy arrays
        data = {
            'array': np.array([1, 2, 3, 4, 5]),
            'scalar': 42,
            'nested': {
                'inner_array': np.array([0.1, 0.2, 0.3]),
                'inner_scalar': 3.14
            }
        }
        
        filename = 'test_data.pkl'
        
        try:
            # Save data
            save_results(data, filename, format='pickle')
            
            # Load data
            loaded_data = load_results(filename, format='pickle')
            
            assert isinstance(loaded_data, dict)
            assert 'array' in loaded_data
            assert 'scalar' in loaded_data
            assert 'nested' in loaded_data
            
            # Check that arrays are preserved
            assert isinstance(loaded_data['array'], np.ndarray)
            assert isinstance(loaded_data['nested']['inner_array'], np.ndarray)
            
            np.testing.assert_array_equal(loaded_data['array'], data['array'])
            np.testing.assert_array_equal(
                loaded_data['nested']['inner_array'], 
                data['nested']['inner_array']
            )
            
        finally:
            import os
            if os.path.exists(filename):
                os.remove(filename)


class TestErrorHandling:
    """Test cases for error handling."""
    
    def test_create_buckets_invalid_method(self):
        """Test create_buckets with invalid method."""
        data = np.random.normal(0, 1, 100)
        
        with pytest.raises(ValueError):
            create_buckets(data, method='invalid_method')
    
    def test_save_load_invalid_format(self):
        """Test save/load with invalid format."""
        data = {'test': 'data'}
        
        with pytest.raises(ValueError):
            save_results(data, 'test.txt', format='invalid')
        
        with pytest.raises(ValueError):
            load_results('test.txt', format='invalid')
    
    def test_plot_with_empty_data(self):
        """Test plotting functions with empty data."""
        # Test with empty var_results
        empty_var_results = {}
        
        fig = plot_var_comparison(empty_var_results)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)
        
        # Test with empty phi
        empty_phi = np.array([]).reshape(0, 3)
        
        fig = plot_cluster_assignments(empty_phi)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


if __name__ == '__main__':
    pytest.main([__file__])
