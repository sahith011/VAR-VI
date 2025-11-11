"""
Unit tests for vi_var.data module.
"""

import pytest
import numpy as np
import pandas as pd
from vi_var.data import DataLoader, SyntheticDataGenerator, create_sample_portfolio_function


class TestDataLoader:
    """Test cases for DataLoader class."""
    
    def test_load_sample_data(self):
        """Test sample data loading."""
        loader = DataLoader()
        data = loader.load_sample_data(n_days=100, random_state=42)
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 100
        assert 'date' in data.columns
        assert 'sp500_ret' in data.columns
        assert 'treasury_yield' in data.columns
        assert 'vix' in data.columns
        assert 'fx_std' in data.columns
    
    def test_compute_historical_returns(self):
        """Test historical returns computation."""
        loader = DataLoader()
        
        # Create sample market data
        market_data = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=100, freq='D'),
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        })
        
        # Create simple portfolio function
        def portfolio_func(market_row):
            return market_row['feature1'] + market_row['feature2']
        
        hist_returns = loader.compute_historical_returns(
            portfolio_func, market_data, D=10, T=20
        )
        
        assert len(hist_returns) == 20
        assert isinstance(hist_returns, np.ndarray)
    
    def test_categorize_returns(self):
        """Test return categorization."""
        loader = DataLoader()
        
        # Create sample returns
        returns = np.random.normal(0, 1, 100)
        
        bucket_returns, bucket_counts = loader.categorize_returns(
            returns, n_buckets=3
        )
        
        assert len(bucket_returns) == 3
        assert len(bucket_counts) == 3
        assert sum(bucket_counts) == len(returns)
        
        # Test with custom boundaries
        custom_boundaries = [-1, 0, 1, 2]
        bucket_returns_custom, bucket_counts_custom = loader.categorize_returns(
            returns, bucket_boundaries=custom_boundaries
        )
        
        assert len(bucket_returns_custom) == 3
        assert sum(bucket_counts_custom) == len(returns)


class TestSyntheticDataGenerator:
    """Test cases for SyntheticDataGenerator class."""
    
    def test_generate_market_data(self):
        """Test market data generation."""
        generator = SyntheticDataGenerator(random_state=42)
        data = generator.generate_market_data(n_days=100, n_features=3)
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 100
        assert data.shape[1] == 3
        assert data.index.name == 'date'
    
    def test_generate_portfolio_scenarios(self):
        """Test portfolio scenario generation."""
        generator = SyntheticDataGenerator(random_state=42)
        market_data = generator.generate_market_data(n_days=100)
        
        scenarios = generator.generate_portfolio_scenarios(
            market_data, n_scenarios=1000
        )
        
        assert 'scenarios' in scenarios
        assert 'portfolio_returns' in scenarios
        assert 'weights' in scenarios
        assert len(scenarios['portfolio_returns']) == 1000
    
    def test_create_2020_style_crisis(self):
        """Test crisis scenario creation."""
        generator = SyntheticDataGenerator(random_state=42)
        base_data = generator.generate_market_data(n_days=100)
        
        crisis_data = generator.create_2020_style_crisis(
            base_data, crisis_start=50, crisis_duration=20
        )
        
        assert len(crisis_data) == len(base_data)
        assert isinstance(crisis_data, pd.DataFrame)


class TestPortfolioFunction:
    """Test cases for portfolio function creation."""
    
    def test_create_sample_portfolio_function(self):
        """Test sample portfolio function creation."""
        portfolio_func = create_sample_portfolio_function()
        
        # Test with sample data
        sample_market = pd.Series([0.01, 0.02])
        portfolio_value = portfolio_func(sample_market)
        
        assert isinstance(portfolio_value, float)
        assert portfolio_value == 0.015  # 0.5 * 0.01 + 0.5 * 0.02
    
    def test_create_sample_portfolio_function_custom_weights(self):
        """Test portfolio function with custom weights."""
        custom_weights = np.array([0.7, 0.3])
        portfolio_func = create_sample_portfolio_function(custom_weights)
        
        sample_market = pd.Series([0.01, 0.02])
        portfolio_value = portfolio_func(sample_market)
        
        expected_value = 0.7 * 0.01 + 0.3 * 0.02
        assert abs(portfolio_value - expected_value) < 1e-10


class TestDataIntegration:
    """Integration tests for data module."""
    
    def test_end_to_end_data_pipeline(self):
        """Test complete data pipeline."""
        # Generate data
        generator = SyntheticDataGenerator(random_state=42)
        market_data = generator.generate_market_data(n_days=200)
        
        # Create portfolio function
        portfolio_func = create_sample_portfolio_function()
        
        # Compute historical returns
        loader = DataLoader()
        hist_returns = loader.compute_historical_returns(
            portfolio_func, market_data, D=10, T=50
        )
        
        # Categorize returns
        bucket_returns, bucket_counts = loader.categorize_returns(
            hist_returns, n_buckets=3
        )
        
        # Verify pipeline
        assert len(hist_returns) == 50
        assert len(bucket_returns) == 3
        assert sum(bucket_counts) == 50
        assert all(len(returns) == count for returns, count in zip(bucket_returns, bucket_counts))
    
    def test_reproducibility(self):
        """Test that results are reproducible with same seed."""
        generator1 = SyntheticDataGenerator(random_state=42)
        generator2 = SyntheticDataGenerator(random_state=42)
        
        data1 = generator1.generate_market_data(n_days=100)
        data2 = generator2.generate_market_data(n_days=100)
        
        np.testing.assert_array_almost_equal(data1.values, data2.values)
    
    def test_data_consistency(self):
        """Test data consistency across different operations."""
        loader = DataLoader()
        data = loader.load_sample_data(n_days=100, random_state=42)
        
        # Check that all columns are numeric (except date)
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        assert len(numeric_cols) == 4  # sp500_ret, treasury_yield, vix, fx_std
        
        # Check that dates are properly formatted
        assert data['date'].dtype == 'datetime64[ns]'
        
        # Check that VIX is positive
        assert (data['vix'] > 0).all()
        
        # Check that FX std is positive
        assert (data['fx_std'] > 0).all()


if __name__ == '__main__':
    pytest.main([__file__])
