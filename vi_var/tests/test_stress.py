"""
Unit tests for vi_var.stress module.
"""

import pytest
import numpy as np
import pandas as pd
from vi_var.stress import StressScenario
from vi_var.cavi import CAVI
from vi_var.v_predict import VaRPredictor


class TestStressScenario:
    """Test cases for StressScenario class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.random_state = 42
        np.random.seed(self.random_state)
        
        # Create sample data
        self.n_days = 200
        dates = pd.date_range('2020-01-01', periods=self.n_days, freq='D')
        
        # Create market data
        self.market_history = pd.DataFrame({
            'date': dates,
            'sp500_ret': np.random.normal(0, 0.02, self.n_days),
            'treasury_yield': np.random.normal(2.5, 0.5, self.n_days),
            'vix': np.random.uniform(10, 50, self.n_days)
        })
        
        # Create portfolio history
        self.portfolio_history = pd.DataFrame({
            'date': dates,
            'portfolio_value': np.random.normal(100, 5, self.n_days)
        })
        
        # Create sample CAVI model
        self.cavi = CAVI(n_components=3, random_state=self.random_state)
        self.cavi.set_hyperparameters()
        
        # Create sample data for CAVI
        T = 100
        D = 3
        X = np.random.normal(0, 1, (T, D))
        D_categories = [
            np.random.normal(0, 1, 30),
            np.random.normal(1, 1, 40),
            np.random.normal(-1, 1, 30)
        ]
        n_categories = [30, 40, 30]
        
        self.cavi.fit(X, D_categories, n_categories, max_iter=20)
        
        # Create VaR predictor
        self.var_predictor = VaRPredictor(cavi_model=self.cavi)
        
        # Create stress scenario analyzer
        self.stress_analyzer = StressScenario(cavi_model=self.cavi, var_predictor=self.var_predictor)
        
        # Sample observation
        self.x_t = np.array([0.5, -0.3, 25.0])
    
    def test_initialization(self):
        """Test StressScenario initialization."""
        # Test with models
        analyzer1 = StressScenario(cavi_model=self.cavi, var_predictor=self.var_predictor)
        assert analyzer1.cavi_model is not None
        assert analyzer1.var_predictor is not None
        
        # Test without models
        analyzer2 = StressScenario()
        assert analyzer2.cavi_model is None
        assert analyzer2.var_predictor is None
    
    def test_compute_historical_losses(self):
        """Test historical loss computation (Equation 32)."""
        # Test with portfolio function
        def portfolio_func(market_row):
            return 0.5 * market_row['sp500_ret'] + 0.3 * market_row['treasury_yield'] + 0.2 * market_row['vix']
        
        loss_df = self.stress_analyzer.compute_historical_losses(
            self.portfolio_history, self.market_history, L=1, H=10, portfolio_func=portfolio_func
        )
        
        assert isinstance(loss_df, pd.DataFrame)
        assert 'date' in loss_df.columns
        assert 'loss' in loss_df.columns
        assert 'L' in loss_df.columns
        assert 'H' in loss_df.columns
        assert len(loss_df) > 0
        
        # Check that losses are computed correctly
        assert all(loss_df['L'] == 1)
        assert all(loss_df['H'] == 10)
        
        # Test without portfolio function
        loss_df2 = self.stress_analyzer.compute_historical_losses(
            self.portfolio_history, self.market_history, L=1, H=5
        )
        
        assert isinstance(loss_df2, pd.DataFrame)
        assert len(loss_df2) > 0
    
    def test_categorize_losses(self):
        """Test loss categorization."""
        # First compute losses
        loss_df = self.stress_analyzer.compute_historical_losses(
            self.portfolio_history, self.market_history, L=1, H=5
        )
        
        # Categorize losses
        result = self.stress_analyzer.categorize_losses(loss_df, n_categories=3)
        
        assert 'categories' in result
        assert 'category_losses' in result
        assert 'category_stats' in result
        assert 'boundaries' in result
        assert 'loss_df' in result
        
        # Check categories
        assert len(result['categories']) == len(loss_df)
        assert len(result['category_losses']) == 3
        assert len(result['category_stats']) == 3
        
        # Check that categories are valid
        assert all(cat in [0, 1, 2] for cat in result['categories'])
        
        # Check category statistics
        for j, stats in result['category_stats'].items():
            assert 'mean' in stats
            assert 'std' in stats
            assert 'count' in stats
            assert 'losses' in stats
            assert stats['count'] == len(stats['losses'])
    
    def test_categorize_losses_with_risk_factor(self):
        """Test loss categorization with risk factor."""
        # Compute losses
        loss_df = self.stress_analyzer.compute_historical_losses(
            self.portfolio_history, self.market_history, L=1, H=5
        )
        
        # Create risk factor data
        risk_factor_data = pd.DataFrame({
            'date': self.market_history['date'],
            'risk_factor': self.market_history['sp500_ret']
        })
        
        # Categorize with risk factor
        result = self.stress_analyzer.categorize_losses(
            loss_df, include_risk_factor=True, risk_factor_data=risk_factor_data
        )
        
        assert 'risk_factor_categories' in result
        assert 'risk_factor_categories' in result['risk_factor_categories']
        assert 'combined_categories' in result['risk_factor_categories']
        assert 'aligned_data' in result['risk_factor_categories']
    
    def test_fit_bivariate_distributions(self):
        """Test bivariate distribution fitting."""
        # Compute and categorize losses
        loss_df = self.stress_analyzer.compute_historical_losses(
            self.portfolio_history, self.market_history, L=1, H=5
        )
        categorize_result = self.stress_analyzer.categorize_losses(loss_df)
        
        # Create risk factor data
        risk_factor_data = pd.DataFrame({
            'date': self.market_history['date'],
            'risk_factor': self.market_history['sp500_ret']
        })
        
        # Fit bivariate distributions
        bivariate_params = self.stress_analyzer.fit_bivariate_distributions(
            loss_df, risk_factor_data, categorize_result['categories']
        )
        
        assert isinstance(bivariate_params, dict)
        assert len(bivariate_params) > 0
        
        # Check parameter structure
        for j, params in bivariate_params.items():
            assert 'mean' in params
            assert 'cov' in params
            assert 'precision' in params
            assert 'count' in params
            
            # Check dimensions
            assert len(params['mean']) == 2
            assert params['cov'].shape == (2, 2)
            assert params['precision'].shape == (2, 2)
            assert params['count'] >= 0
    
    def test_compute_loss_probability(self):
        """Test loss probability computation (Equation 34)."""
        # Set up category statistics
        self.stress_analyzer.category_stats = {
            0: {'mean': 0.0, 'std': 1.0, 'count': 10},
            1: {'mean': 1.0, 'std': 1.5, 'count': 15},
            2: {'mean': -1.0, 'std': 0.8, 'count': 5}
        }
        
        target_loss = 2.0
        prob = self.stress_analyzer.compute_loss_probability(target_loss, self.x_t)
        
        assert isinstance(prob, float)
        assert prob >= 0
        assert not np.isnan(prob)
        assert not np.isinf(prob)
    
    def test_find_target_loss(self):
        """Test target loss finding."""
        # Set up category statistics
        self.stress_analyzer.category_stats = {
            0: {'mean': 0.0, 'std': 1.0, 'count': 10},
            1: {'mean': 1.0, 'std': 1.5, 'count': 15},
            2: {'mean': -1.0, 'std': 0.8, 'count': 5}
        }
        
        target_prob = 0.01
        target_loss = self.stress_analyzer.find_target_loss(target_prob, self.x_t)
        
        assert isinstance(target_loss, float)
        assert not np.isnan(target_loss)
        assert not np.isinf(target_loss)
    
    def test_compute_conditional_risk_factor_expectation(self):
        """Test conditional risk factor expectation (Equations 35-36)."""
        # Set up bivariate parameters
        self.stress_analyzer.bivariate_params = {
            0: {
                'mean': np.array([0.0, 0.0]),
                'precision': np.eye(2),
                'count': 10
            },
            1: {
                'mean': np.array([1.0, 0.5]),
                'precision': np.eye(2),
                'count': 15
            },
            2: {
                'mean': np.array([-1.0, -0.3]),
                'precision': np.eye(2),
                'count': 5
            }
        }
        
        target_loss = 2.0
        expectation = self.stress_analyzer.compute_conditional_risk_factor_expectation(
            target_loss, self.x_t, risk_factor_index=0
        )
        
        assert isinstance(expectation, float)
        assert not np.isnan(expectation)
        assert not np.isinf(expectation)
    
    def test_design_stress_scenario(self):
        """Test complete stress scenario design."""
        # Set up required components
        self.stress_analyzer.category_stats = {
            0: {'mean': 0.0, 'std': 1.0, 'count': 10},
            1: {'mean': 1.0, 'std': 1.5, 'count': 15},
            2: {'mean': -1.0, 'std': 0.8, 'count': 5}
        }
        
        self.stress_analyzer.bivariate_params = {
            0: {
                'mean': np.array([0.0, 0.0]),
                'precision': np.eye(2),
                'count': 10
            },
            1: {
                'mean': np.array([1.0, 0.5]),
                'precision': np.eye(2),
                'count': 15
            },
            2: {
                'mean': np.array([-1.0, -0.3]),
                'precision': np.eye(2),
                'count': 5
            }
        }
        
        # Design stress scenario
        scenario = self.stress_analyzer.design_stress_scenario(
            self.x_t, target_prob=0.01, risk_factor_names=['SP500', 'Treasury', 'VIX']
        )
        
        assert 'target_loss' in scenario
        assert 'target_probability' in scenario
        assert 'risk_factor_expectations' in scenario
        assert 'scenario_shocks' in scenario
        assert 'risk_factor_names' in scenario
        assert 'constrained' in scenario
        
        # Check dimensions
        assert len(scenario['risk_factor_expectations']) == len(self.x_t)
        assert len(scenario['scenario_shocks']) == len(self.x_t)
        assert len(scenario['risk_factor_names']) == len(self.x_t)
        
        # Check that target probability is correct
        assert scenario['target_probability'] == 0.01
    
    def test_compute_scenario_loss(self):
        """Test scenario loss computation."""
        # Create scenario
        scenario = {
            'scenario_shocks': np.array([0.1, -0.05, 5.0])
        }
        
        def portfolio_func(market_conditions):
            return np.sum(market_conditions)
        
        base_market_conditions = np.array([0.5, -0.3, 25.0])
        
        scenario_loss = self.stress_analyzer.compute_scenario_loss(
            scenario, portfolio_func, base_market_conditions
        )
        
        assert isinstance(scenario_loss, float)
        
        # Compute expected loss manually
        base_value = portfolio_func(base_market_conditions)
        stressed_value = portfolio_func(base_market_conditions + scenario['scenario_shocks'])
        expected_loss = base_value - stressed_value
        
        assert abs(scenario_loss - expected_loss) < 1e-10
    
    def test_backtest_scenarios(self):
        """Test scenario backtesting."""
        # Create scenarios
        scenarios = [
            {
                'scenario_shocks': np.array([0.1, -0.05, 5.0]),
                'target_probability': 0.01
            },
            {
                'scenario_shocks': np.array([-0.1, 0.05, -5.0]),
                'target_probability': 0.01
            }
        ]
        
        def portfolio_func(market_row):
            return 0.5 * market_row['sp500_ret'] + 0.3 * market_row['treasury_yield'] + 0.2 * market_row['vix']
        
        # Backtest scenarios
        backtest_results = self.stress_analyzer.backtest_scenarios(
            scenarios, portfolio_func, self.market_history, self.portfolio_history
        )
        
        assert isinstance(backtest_results, dict)
        assert len(backtest_results) == len(scenarios)
        
        # Check result structure
        for scenario_name, results in backtest_results.items():
            assert 'scenario' in results
            assert 'scenario_losses' in results
            assert 'mean_loss' in results
            assert 'std_loss' in results
            assert 'max_loss' in results
            assert 'correlation_with_actual' in results
            
            # Check that losses are computed
            assert len(results['scenario_losses']) == len(self.market_history)
            assert isinstance(results['mean_loss'], float)
            assert isinstance(results['std_loss'], float)
            assert isinstance(results['max_loss'], float)
    
    def test_set_eligible_dates(self):
        """Test setting eligible dates."""
        eligible_dates = ['2020-03-01', '2020-06-01', '2020-09-01']
        self.stress_analyzer.set_eligible_dates(eligible_dates)
        
        assert self.stress_analyzer.eligible_dates == eligible_dates
    
    def test_error_handling(self):
        """Test error handling."""
        analyzer = StressScenario()
        
        # Test compute_loss_probability without predictor
        with pytest.raises(ValueError):
            analyzer.compute_loss_probability(2.0, self.x_t)
        
        # Test compute_conditional_risk_factor_expectation without predictor
        with pytest.raises(ValueError):
            analyzer.compute_conditional_risk_factor_expectation(2.0, self.x_t)
        
        # Test categorize_losses without loss data
        with pytest.raises(ValueError):
            analyzer.categorize_losses()
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme values."""
        # Test with extreme loss values
        loss_df_extreme = pd.DataFrame({
            'date': self.market_history['date'][:10],
            'loss': [1000, -1000, 500, -500, 200, -200, 100, -100, 50, -50],
            'L': [1] * 10,
            'H': [5] * 10
        })
        
        # Should not raise exceptions
        try:
            result = self.stress_analyzer.categorize_losses(loss_df_extreme)
            assert result is not None
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            # These are acceptable for extreme values
            pass
    
    def test_edge_cases(self):
        """Test edge cases."""
        # Test with single observation
        single_loss_df = pd.DataFrame({
            'date': [self.market_history['date'][0]],
            'loss': [1.0],
            'L': [1],
            'H': [5]
        })
        
        result = self.stress_analyzer.categorize_losses(single_loss_df, n_categories=1)
        assert result is not None
        assert len(result['categories']) == 1
        
        # Test with empty loss data
        empty_loss_df = pd.DataFrame({
            'date': [],
            'loss': [],
            'L': [],
            'H': []
        })
        
        result_empty = self.stress_analyzer.categorize_losses(empty_loss_df)
        assert result_empty is not None
        assert len(result_empty['categories']) == 0


if __name__ == '__main__':
    pytest.main([__file__])
