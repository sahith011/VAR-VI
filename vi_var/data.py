"""
Data loading and synthetic data generation module.

Implements data loaders for real market data and synthetic data generators
for testing and validation purposes for the VI-VAR approach described in the paper.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from scipy import stats
import warnings


class DataLoader:
    """
    Data loader for real market data.
    
    Handles loading and preprocessing of market data including:
    - S&P 500 returns
    - 10-year Treasury yields
    - VIX volatility index
    - Foreign exchange standard deviations
    """
    
    def __init__(self):
        self.data = None
        self.features = None
        
    def load_sample_data(self, n_days: int = 1000, random_state: int = 42) -> pd.DataFrame:
        """
        Load synthetic sample data for demonstration.
        
        Parameters:
        -----------
        n_days : int
            Number of days of data to generate
        random_state : int
            Random seed for reproducibility
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with columns: date, sp500_ret, treasury_yield, vix, fx_std
        """
        np.random.seed(random_state)
        
        # Generate realistic market data
        dates = pd.date_range(start='2020-01-01', periods=n_days, freq='D')
        
        # S&P 500 returns (with volatility clustering)
        sp500_vol = self._generate_volatility_clustering(n_days, random_state)
        sp500_ret = np.random.normal(0.0005, sp500_vol, n_days)  # ~0.05% daily return
        
        # 10-year Treasury yields (mean-reverting)
        treasury_yield = self._generate_mean_reverting_series(n_days, 2.5, 0.02, random_state)
        
        # VIX (inverse relationship with market returns)
        vix_base = 20 + 10 * np.abs(sp500_ret) * 100  # VIX spikes with negative returns
        vix = np.maximum(vix_base + np.random.normal(0, 2, n_days), 10)
        
        # FX standard deviation (related to volatility)
        fx_std = 0.5 + 0.1 * vix + np.random.normal(0, 0.1, n_days)
        fx_std = np.maximum(fx_std, 0.1)
        
        data = pd.DataFrame({
            'date': dates,
            'sp500_ret': sp500_ret,
            'treasury_yield': treasury_yield,
            'vix': vix,
            'fx_std': fx_std
        })
        
        self.data = data
        return data
    
    def _generate_volatility_clustering(self, n_days: int, random_state: int) -> np.ndarray:
        """Generate volatility clustering using GARCH-like process."""
        np.random.seed(random_state)
        vol = np.zeros(n_days)
        vol[0] = 0.02  # Initial volatility
        
        for t in range(1, n_days):
            vol[t] = 0.0001 + 0.05 * vol[t-1]**2 + 0.9 * vol[t-1]
            if np.random.random() < 0.05:  # 5% chance of volatility spike
                vol[t] *= 3
                
        return np.sqrt(vol)
    
    def _generate_mean_reverting_series(self, n_days: int, mean: float, 
                                      volatility: float, random_state: int) -> np.ndarray:
        """Generate mean-reverting series (e.g., interest rates)."""
        np.random.seed(random_state)
        series = np.zeros(n_days)
        series[0] = mean
        
        for t in range(1, n_days):
            series[t] = series[t-1] + 0.1 * (mean - series[t-1]) + np.random.normal(0, volatility)
            
        return series
    
    def compute_historical_returns(self, portfolio_func: Callable, 
                                 market_data: pd.DataFrame, 
                                 D: int, T: int) -> np.ndarray:
        """
        Compute historical returns for portfolio under historical risk factor changes.
        
        Implements the Hist_Ret_t calculation from the paper:
        Hist_Ret_t = [P&L_{t,1} ... P&L_{t,T}] where each P&L_{t,i} is the change 
        in value of the current portfolio under historical risk factor changes 
        from (t-D-i) to (t-i).
        
        Parameters:
        -----------
        portfolio_func : Callable
            Function that computes portfolio value given market conditions
        market_data : pd.DataFrame
            Historical market data
        D : int
            Lookback period for risk factor changes
        T : int
            Number of historical scenarios to generate
            
        Returns:
        --------
        np.ndarray
            Array of shape (T,) containing historical returns
        """
        n_days = len(market_data)
        hist_returns = np.zeros(T)
        
        # Current market conditions (most recent)
        current_market = market_data.iloc[-1]
        current_portfolio_value = portfolio_func(current_market)
        
        for i in range(T):
            # Historical period: from (t-D-i) to (t-i)
            start_idx = max(0, n_days - D - i)
            end_idx = max(0, n_days - i)
            
            if end_idx > start_idx:
                historical_market = market_data.iloc[end_idx-1]
                historical_portfolio_value = portfolio_func(historical_market)
                
                # P&L is the change in portfolio value
                hist_returns[i] = current_portfolio_value - historical_portfolio_value
        
        return hist_returns
    
    def categorize_returns(self, returns: np.ndarray, 
                          n_buckets: int = 3, 
                          bucket_boundaries: Optional[List[float]] = None) -> Tuple[List[np.ndarray], List[int]]:
        """
        Categorize returns into J buckets per equation (6) in the paper.
        
        Parameters:
        -----------
        returns : np.ndarray
            Array of historical returns
        n_buckets : int
            Number of buckets (J)
        bucket_boundaries : Optional[List[float]]
            Custom bucket boundaries. If None, auto-compute quantile boundaries.
            
        Returns:
        --------
        Tuple[List[np.ndarray], List[int]]
            Tuple of (bucket_returns_list, bucket_counts_list)
        """
        if bucket_boundaries is None:
            # Auto-compute quantile boundaries
            quantiles = np.linspace(0, 1, n_buckets + 1)
            bucket_boundaries = np.quantile(returns, quantiles)
        else:
            # Ensure boundaries cover full range: extend to -inf/+inf if necessary
            bucket_boundaries = list(bucket_boundaries)
            if bucket_boundaries[0] != -np.inf:
                bucket_boundaries[0] = -np.inf
            if bucket_boundaries[-1] != np.inf:
                bucket_boundaries[-1] = np.inf
        
        bucket_returns = []
        bucket_counts = []
        
        for j in range(n_buckets):
            lower_bound = bucket_boundaries[j]
            upper_bound = bucket_boundaries[j + 1]

            # Get returns in this bucket (handles out-of-bound values)
            mask = (returns >= lower_bound) & (returns < upper_bound)
            if j == n_buckets - 1:  # Include upper bound for last bucket
                mask = (returns >= lower_bound) & (returns <= upper_bound)
                
            bucket_returns.append(returns[mask])
            bucket_counts.append(np.sum(mask))
        
        return bucket_returns, bucket_counts


class SyntheticDataGenerator:
    """
    Synthetic data generator for testing and validation.
    
    Generates realistic market data and portfolio scenarios for testing
    the VI-VAR implementation.
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        # Use per-instance RNG to avoid global state interference and ensure reproducibility
        self.rng = np.random.RandomState(random_state)
    
    def generate_market_data(self, n_days: int = 1000, 
                           n_features: int = 3) -> pd.DataFrame:
        """
        Generate synthetic market data with realistic characteristics.
        
        Parameters:
        -----------
        n_days : int
            Number of days to generate
        n_features : int
            Number of risk factors
            
        Returns:
        --------
        pd.DataFrame
            Generated market data
        """
        dates = pd.date_range(start='2020-01-01', periods=n_days, freq='D')
        
        # Generate correlated features
        correlation_matrix = np.array([
            [1.0, -0.7, 0.3],    # Feature 1 vs others
            [-0.7, 1.0, -0.2],   # Feature 2 vs others  
            [0.3, -0.2, 1.0]     # Feature 3 vs others
        ])[:n_features, :n_features]
        
        # Ensure positive definite
        correlation_matrix = self._ensure_positive_definite(correlation_matrix)
        
        # Generate multivariate normal data
        means = np.array([0.001, 0.0005, 0.002])[:n_features]  # Daily returns
        stds = np.array([0.02, 0.015, 0.025])[:n_features]     # Daily volatilities
        
        cov_matrix = np.outer(stds, stds) * correlation_matrix
        data = self.rng.multivariate_normal(means, cov_matrix, n_days)
        
        # Add some realistic features
        feature_names = ['sp500_ret', 'treasury_yield', 'vix'][:n_features]
        
        df = pd.DataFrame(data, columns=feature_names, index=dates)
        df.index.name = 'date'
        
        return df
    
    def _ensure_positive_definite(self, matrix: np.ndarray) -> np.ndarray:
        """Ensure matrix is positive definite."""
        eigenvals, eigenvecs = np.linalg.eigh(matrix)
        eigenvals = np.maximum(eigenvals, 1e-8)  # Ensure positive eigenvalues
        return eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    
    def generate_portfolio_scenarios(self, market_data: pd.DataFrame,
                                   portfolio_weights: Optional[np.ndarray] = None,
                                   n_scenarios: int = 1000) -> Dict:
        """
        Generate portfolio scenarios for testing.
        
        Parameters:
        -----------
        market_data : pd.DataFrame
            Market data to use for scenarios
        portfolio_weights : Optional[np.ndarray]
            Portfolio weights. If None, use equal weights.
        n_scenarios : int
            Number of scenarios to generate
            
        Returns:
        --------
        Dict
            Dictionary containing scenarios and portfolio information
        """
        if portfolio_weights is None:
            portfolio_weights = np.ones(market_data.shape[1]) / market_data.shape[1]

        # Generate scenarios by resampling market data using instance RNG
        scenario_indices = self.rng.choice(len(market_data), n_scenarios, replace=True)
        scenarios = market_data.iloc[scenario_indices]
        
        # Compute portfolio returns
        portfolio_returns = (scenarios * portfolio_weights).sum(axis=1)
        
        return {
            'scenarios': scenarios,
            'portfolio_returns': portfolio_returns,
            'weights': portfolio_weights,
            'market_data': market_data
        }
    
    def create_2020_style_crisis(self, base_data: pd.DataFrame, 
                               crisis_start: int = 200,
                               crisis_duration: int = 100) -> pd.DataFrame:
        """
        Create a 2020-style market crisis in synthetic data.
        
        Parameters:
        -----------
        base_data : pd.DataFrame
            Base market data
        crisis_start : int
            Day when crisis starts
        crisis_duration : int
            Duration of crisis in days
            
        Returns:
        --------
        pd.DataFrame
            Market data with crisis period
        """
        data = base_data.copy()
        
        # Crisis period: increased volatility and negative returns
        crisis_end = min(crisis_start + crisis_duration, len(data))
        
        for i in range(crisis_start, crisis_end):
            # Increase volatility
            data.iloc[i] *= 2.0
            
            # Add negative bias during crisis
            if i < crisis_start + crisis_duration // 2:  # First half: sharp decline
                data.iloc[i] -= np.abs(data.iloc[i]) * 0.5
            else:  # Second half: recovery
                data.iloc[i] += np.abs(data.iloc[i]) * 0.3
        
        return data


def create_sample_portfolio_function(weights: np.ndarray = None) -> Callable:
    """
    Create a sample portfolio valuation function.
    
    Parameters:
    -----------
    weights : np.ndarray
        Portfolio weights. If None, use 50% S&P, 50% Treasury (as in paper example).
        
    Returns:
    --------
    Callable
        Portfolio valuation function
    """
    if weights is None:
        weights = np.array([0.5, 0.5])  # 50% S&P, 50% Treasury
    
    def portfolio_func(market_conditions: pd.Series) -> float:
        """
        Compute portfolio value given market conditions.
        
        Parameters:
        -----------
        market_conditions : pd.Series
            Market data for one time period
            
        Returns:
        --------
        float
            Portfolio value
        """
        # Simple linear portfolio: weighted sum of numeric features
        # Convert to numeric, skipping non-numeric columns like dates
        numeric_values = pd.to_numeric(market_conditions, errors='coerce').dropna().values[:len(weights)]
        if len(numeric_values) == 0:
            return 0.0
        # Pad with zeros if fewer numeric values than weights
        if len(numeric_values) < len(weights):
            numeric_values = np.pad(numeric_values, (0, len(weights) - len(numeric_values)), 'constant')
        return float(np.dot(weights, numeric_values[:len(weights)]))
    
    return portfolio_func


def prepare_market_data_for_vi(data: pd.DataFrame, 
                              d_days: int = 1,
                              lookback_days: int = 250) -> pd.DataFrame:
    """
    Prepare market data for VI-VAR analysis as described in the paper.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Raw market data
    d_days : int
        Number of days for VaR calculation (D in the paper)
    lookback_days : int
        Number of days for historical data window
        
    Returns:
    --------
    pd.DataFrame
        Prepared market data with features for clustering
    """
    # Create a copy to avoid modifying the original data
    prepared_data = data.copy()
    
    # Normalize features to z-scores based on the lookback window
    for column in ['sp500_ret', 'treasury_yield', 'vix', 'fx_std']:
        if column in prepared_data.columns:
            # Calculate rolling mean and std
            rolling_mean = prepared_data[column].rolling(window=lookback_days).mean()
            rolling_std = prepared_data[column].rolling(window=lookback_days).std()
            
            # Calculate z-scores
            z_score = (prepared_data[column] - rolling_mean) / rolling_std
            prepared_data[f'{column}_z'] = z_score
    
    # Create features for clustering based on the paper's examples
    if d_days == 1:
        # For 1-day VaR
        prepared_data['treasury_change_1d'] = prepared_data['treasury_yield'].diff()
        prepared_data['vix_change_5d'] = prepared_data['vix'].diff(periods=5)
        
        # Calculate FX std over 5 days
        if 'sp500_ret' in prepared_data.columns:  # Using sp500_ret as proxy for FX if not available
            prepared_data['fx_std_5d'] = prepared_data['sp500_ret'].rolling(window=5).std()
        else:
            prepared_data['fx_std_5d'] = 0
            
        # Difference between recent and long-term volatility
        prepared_data['fx_std_diff'] = prepared_data['fx_std_5d'] - prepared_data['fx_std_5d'].rolling(window=lookback_days).mean()
        
        # Final feature set for 1-day VaR
        feature_columns = [
            'treasury_change_1d',
            'vix_change_5d',
            'fx_std_diff'
        ]
    else:
        # For D-day VaR (D > 1)
        prepared_data['treasury_change_5d'] = prepared_data['treasury_yield'].diff(periods=5)
        
        # If DXY is not available, use a proxy
        if 'sp500_ret' in prepared_data.columns:
            prepared_data['dxy_change_10d'] = prepared_data['sp500_ret'].diff(periods=10)
        else:
            prepared_data['dxy_change_10d'] = 0
            
        # Calculate FX std over 5 days
        if 'sp500_ret' in prepared_data.columns:  # Using sp500_ret as proxy for FX if not available
            prepared_data['fx_std_5d'] = prepared_data['sp500_ret'].rolling(window=5).std()
        else:
            prepared_data['fx_std_5d'] = 0
            
        # Difference between recent and long-term volatility
        prepared_data['fx_std_diff'] = prepared_data['fx_std_5d'] - prepared_data['fx_std_5d'].rolling(window=lookback_days).mean()
        
        # Final feature set for D-day VaR
        feature_columns = [
            'treasury_change_5d',
            'dxy_change_10d',
            'fx_std_diff'
        ]
    
    # Ensure all feature columns exist
    for col in feature_columns:
        if col not in prepared_data.columns:
            prepared_data[col] = 0
    
    # Create the final feature matrix
    features = prepared_data[feature_columns].fillna(0)
    
    # Add the features to the prepared data
    for col in feature_columns:
        prepared_data[f'feature_{col}'] = features[col]
    
    return prepared_data


def compute_portfolio_returns(data: pd.DataFrame, 
                            portfolio_func: Callable,
                            d_days: int = 1) -> pd.Series:
    """
    Compute portfolio returns for D-day periods.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Market data
    portfolio_func : Callable
        Function to compute portfolio value
    d_days : int
        Number of days for the return calculation
        
    Returns:
    --------
    pd.Series
        Portfolio returns for D-day periods
    """
    portfolio_values = data.apply(portfolio_func, axis=1)
    return portfolio_values.diff(periods=d_days)


def create_return_categories(returns: pd.Series, 
                           n_categories: int = 3,
                           quantiles: Optional[List[float]] = None) -> Tuple[pd.Series, List[float]]:
    """
    Create return categories for the VI-VAR model.
    
    Parameters:
    -----------
    returns : pd.Series
        Portfolio returns
    n_categories : int
        Number of categories (J in the paper)
    quantiles : Optional[List[float]]
        Custom quantile boundaries. If None, use equally spaced quantiles.
        
    Returns:
    --------
    Tuple[pd.Series, List[float]]
        Tuple of (categories, boundaries)
    """
    if quantiles is None:
        quantiles = np.linspace(0, 1, n_categories + 1)
    
    boundaries = np.quantile(returns.dropna(), quantiles)
    
    # Create categories
    categories = pd.cut(returns, bins=boundaries, labels=range(1, n_categories + 1), include_lowest=True)
    
    return categories, boundaries.tolist()