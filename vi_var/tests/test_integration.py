"""
Integration tests for the complete vi_var pipeline.
"""

import pytest
import numpy as np
import pandas as pd
from vi_var.data import DataLoader, SyntheticDataGenerator, create_sample_portfolio_function
from vi_var.cavi import CAVI
from vi_var.v_predict import VaRPredictor
from vi_var.stress import StressScenario
from vi_var.utils import plot_var_comparison, compute_var_metrics


class TestEndToEndPipeline:
    """Test complete end-to-end pipeline."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.random_state = 42
        np.random.seed(self.random_state)
        
        # Generate synthetic data
        self.generator = SyntheticDataGenerator(random_state=self.random_state)
        self.market_data = self.generator.generate_market_data(n_days=500, n_features=3)
        
        # Create portfolio function
        self.portfolio_func = create_sample_portfolio_function()
        
        # Set up parameters
        self.D = 10  # Lookback period
        self.T = 250  # Historical scenarios
        self.K = 3   # Number of clusters
        self.J = 3   # Number of buckets
        
        # Confidence levels for VaR
        self.confidence_levels = [0.95, 0.975]
    
    def test_complete_var_pipeline(self):
        """Test complete VaR computation pipeline."""
        # Step 1: Generate historical returns
        loader = DataLoader()
        hist_returns = loader.compute_historical_returns(
            self.portfolio_func, self.market_data, D=self.D, T=self.T
        )
        
        assert len(hist_returns) == self.T
        
        # Step 2: Categorize returns
        bucket_returns, bucket_counts = loader.categorize_returns(
            hist_returns, n_buckets=self.J
        )
        
        assert len(bucket_returns) == self.J
        assert sum(bucket_counts) == self.T
        
        # Step 3: Prepare data for CAVI
        # Use recent market data for fitting
        recent_data = self.market_data.iloc[-self.T:].values
        
        # Step 4: Fit CAVI model
        cavi = CAVI(n_components=self.K, n_buckets=self.J, random_state=self.random_state)
        cavi.set_hyperparameters()
        
        # Fit the model
        cavi_results = cavi.fit(recent_data, bucket_returns, bucket_counts, 
                              max_iter=50, tol=1e-6, verbose=False)
        
        assert cavi_results['converged'] or cavi_results['n_iterations'] > 0
        assert len(cavi_results['elbo_history']) > 0
        
        # Step 5: Create VaR predictor
        var_predictor = VaRPredictor(cavi_model=cavi)
        
        # Step 6: Compute VaR for current observation
        current_observation = self.market_data.iloc[-1].values
        
        var_results = var_predictor.compute_var(
            current_observation, bucket_returns, bucket_counts, self.confidence_levels
        )
        
        assert 'var_results' in var_results
        assert 0.95 in var_results['var_results']
        assert 0.975 in var_results['var_results']
        
        # Step 7: Compare with standard methods
        all_returns = np.concatenate(bucket_returns)
        comparison = var_predictor.compare_var_methods(
            current_observation, bucket_returns, bucket_counts, self.confidence_levels
        )
        
        assert 'vi_var' in comparison
        assert 'historical_var' in comparison
        assert 'gaussian_var' in comparison
        
        # Verify that all methods produce valid VaR values
        for method in ['vi_var', 'historical_var', 'gaussian_var']:
            assert 0.95 in comparison[method]
            assert 0.975 in comparison[method]
            assert not np.isnan(comparison[method][0.95])
            assert not np.isnan(comparison[method][0.975])
    
    def test_stress_scenario_pipeline(self):
        """Test complete stress scenario pipeline."""
        # Step 1: Generate portfolio history
        portfolio_values = []
        for i in range(len(self.market_data)):
            portfolio_value = self.portfolio_func(self.market_data.iloc[i])
            portfolio_values.append(portfolio_value)
        
        portfolio_history = pd.DataFrame({
            'date': self.market_data.index,
            'portfolio_value': portfolio_values
        })
        
        # Step 2: Compute historical losses
        stress_analyzer = StressScenario()
        
        loss_df = stress_analyzer.compute_historical_losses(
            portfolio_history, self.market_data, L=1, H=10, portfolio_func=self.portfolio_func
        )
        
        assert len(loss_df) > 0
        assert 'loss' in loss_df.columns
        
        # Step 3: Categorize losses
        categorize_result = stress_analyzer.categorize_losses(loss_df, n_categories=self.J)
        
        assert 'categories' in categorize_result
        assert 'category_stats' in categorize_result
        
        # Step 4: Fit bivariate distributions
        risk_factor_data = pd.DataFrame({
            'date': self.market_data.index,
            'risk_factor': self.market_data.iloc[:, 0]  # First risk factor
        })
        
        bivariate_params = stress_analyzer.fit_bivariate_distributions(
            loss_df, risk_factor_data, categorize_result['categories']
        )
        
        assert isinstance(bivariate_params, dict)
        assert len(bivariate_params) > 0
        
        # Step 5: Design stress scenario
        current_observation = self.market_data.iloc[-1].values
        scenario = stress_analyzer.design_stress_scenario(
            current_observation, target_prob=0.01,
            risk_factor_names=['SP500', 'Treasury', 'VIX']
        )
        
        assert 'target_loss' in scenario
        assert 'scenario_shocks' in scenario
        assert 'risk_factor_expectations' in scenario
        
        # Step 6: Compute scenario loss
        scenario_loss = stress_analyzer.compute_scenario_loss(
            scenario, self.portfolio_func, current_observation
        )
        
        assert isinstance(scenario_loss, float)
        assert not np.isnan(scenario_loss)
    
    def test_multi_day_var(self):
        """Test multi-day VaR computation."""
        # Set up basic components
        loader = DataLoader()
        hist_returns = loader.compute_historical_returns(
            self.portfolio_func, self.market_data, D=self.D, T=self.T
        )
        bucket_returns, bucket_counts = loader.categorize_returns(hist_returns, n_buckets=self.J)
        
        # Fit CAVI model
        cavi = CAVI(n_components=self.K, random_state=self.random_state)
        cavi.set_hyperparameters()
        recent_data = self.market_data.iloc[-self.T:].values
        cavi.fit(recent_data, bucket_returns, bucket_counts, max_iter=30)
        
        # Create VaR predictor
        var_predictor = VaRPredictor(cavi_model=cavi)
        
        # Test multi-day VaR
        current_observation = self.market_data.iloc[-1].values
        horizons = [1, 5, 10]
        
        for horizon in horizons:
            multi_day_results = var_predictor.compute_multi_day_var(
                current_observation, bucket_returns, bucket_counts, 
                horizon=horizon, confidence_levels=self.confidence_levels
            )
            
            assert 'one_day_var' in multi_day_results
            assert 'multi_day_var' in multi_day_results
            assert multi_day_results['horizon'] == horizon
            assert multi_day_results['scaling_factor'] == np.sqrt(horizon)
            
            # Verify scaling
            for alpha in self.confidence_levels:
                expected_multi_day = multi_day_results['one_day_var'][alpha] * np.sqrt(horizon)
                actual_multi_day = multi_day_results['multi_day_var'][alpha]
                assert abs(actual_multi_day - expected_multi_day) < 1e-10
    
    def test_crisis_scenario(self):
        """Test pipeline with 2020-style crisis scenario."""
        # Create crisis data
        crisis_data = self.generator.create_2020_style_crisis(
            self.market_data, crisis_start=200, crisis_duration=50
        )
        
        # Run VaR pipeline on crisis data
        loader = DataLoader()
        hist_returns = loader.compute_historical_returns(
            self.portfolio_func, crisis_data, D=self.D, T=self.T
        )
        
        # Check that crisis affects returns
        crisis_returns = hist_returns[-50:]  # Last 50 returns (crisis period)
        normal_returns = hist_returns[:-50]   # Earlier returns (normal period)
        
        # Crisis should increase volatility
        assert np.std(crisis_returns) > np.std(normal_returns)
        
        # Continue with VaR computation
        bucket_returns, bucket_counts = loader.categorize_returns(hist_returns, n_buckets=self.J)
        
        cavi = CAVI(n_components=self.K, random_state=self.random_state)
        cavi.set_hyperparameters()
        recent_data = crisis_data.iloc[-self.T:].values
        cavi.fit(recent_data, bucket_returns, bucket_counts, max_iter=30)
        
        var_predictor = VaRPredictor(cavi_model=cavi)
        current_observation = crisis_data.iloc[-1].values
        
        var_results = var_predictor.compute_var(
            current_observation, bucket_returns, bucket_counts, self.confidence_levels
        )
        
        # VaR should be more extreme during crisis
        assert var_results['var_results'][0.95] < 0  # Negative VaR (losses)
        assert var_results['var_results'][0.975] < var_results['var_results'][0.95]
    
    def test_performance_benchmark(self):
        """Test performance with larger dataset."""
        # Generate larger dataset
        large_market_data = self.generator.generate_market_data(n_days=1000, n_features=3)
        
        # Time the pipeline
        import time
        
        start_time = time.time()
        
        # Run pipeline
        loader = DataLoader()
        hist_returns = loader.compute_historical_returns(
            self.portfolio_func, large_market_data, D=20, T=500
        )
        bucket_returns, bucket_counts = loader.categorize_returns(hist_returns, n_buckets=5)
        
        cavi = CAVI(n_components=5, random_state=self.random_state)
        cavi.set_hyperparameters()
        recent_data = large_market_data.iloc[-500:].values
        cavi.fit(recent_data, bucket_returns, bucket_counts, max_iter=30)
        
        var_predictor = VaRPredictor(cavi_model=cavi)
        current_observation = large_market_data.iloc[-1].values
        
        var_results = var_predictor.compute_var(
            current_observation, bucket_returns, bucket_counts, self.confidence_levels
        )
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Should complete within reasonable time (adjust threshold as needed)
        assert execution_time < 60  # 60 seconds
        
        # Verify results are valid
        assert 'var_results' in var_results
        assert not np.any(np.isnan(list(var_results['var_results'].values())))
    
    def test_reproducibility(self):
        """Test that results are reproducible with same random seed."""
        # Run pipeline twice with same seed
        results1 = self._run_pipeline(self.random_state)
        results2 = self._run_pipeline(self.random_state)
        
        # Results should be identical
        np.testing.assert_array_almost_equal(
            results1['var_results'][0.95], results2['var_results'][0.95]
        )
        np.testing.assert_array_almost_equal(
            results1['var_results'][0.975], results2['var_results'][0.975]
        )
        
        np.testing.assert_array_almost_equal(
            results1['q_pred'], results2['q_pred']
        )
        np.testing.assert_array_almost_equal(
            results1['p_dt'], results2['p_dt']
        )
    
    def _run_pipeline(self, random_state):
        """Helper method to run the VaR pipeline."""
        np.random.seed(random_state)
        
        loader = DataLoader()
        hist_returns = loader.compute_historical_returns(
            self.portfolio_func, self.market_data, D=self.D, T=self.T
        )
        bucket_returns, bucket_counts = loader.categorize_returns(hist_returns, n_buckets=self.J)
        
        cavi = CAVI(n_components=self.K, random_state=random_state)
        cavi.set_hyperparameters()
        recent_data = self.market_data.iloc[-self.T:].values
        cavi.fit(recent_data, bucket_returns, bucket_counts, max_iter=20)
        
        var_predictor = VaRPredictor(cavi_model=cavi)
        current_observation = self.market_data.iloc[-1].values
        
        return var_predictor.compute_var(
            current_observation, bucket_returns, bucket_counts, self.confidence_levels
        )


if __name__ == '__main__':
    pytest.main([__file__])
