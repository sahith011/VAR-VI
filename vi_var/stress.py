"""
Stress scenario design and analysis module.

Implements stress scenario pipeline including Loss_{t,L,H} calculation (Equation 32),
category fitting, bivariate calibrations, and conditional estimates (Equations 34-36).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Callable
from scipy.stats import norm, multivariate_normal
from scipy.optimize import minimize_scalar
import warnings


class StressScenario:
    """
    Stress scenario design and analysis.
    
    Implements the stress testing framework from the paper including
    historical loss calculation, category fitting, and scenario generation.
    """
    
    def __init__(self, cavi_model=None, var_predictor=None):
        """
        Initialize stress scenario analyzer.
        
        Parameters:
        -----------
        cavi_model : CAVI
            Fitted CAVI model
        var_predictor : VaRPredictor
            VaR predictor instance
        """
        self.cavi_model = cavi_model
        self.var_predictor = var_predictor
        
        # Stress scenario parameters
        self.loss_data = None
        self.category_stats = None
        self.bivariate_params = None
        self.eligible_dates = None
    
    def compute_historical_losses(self, portfolio_history: pd.DataFrame,
                                market_history: pd.DataFrame,
                                L: int = 1, H: int = 10,
                                portfolio_func: Optional[Callable] = None) -> pd.DataFrame:
        """
        Compute historical Loss_{t,L,H} per Equation (32).
        
        Parameters:
        -----------
        portfolio_history : pd.DataFrame
            Historical portfolio values
        market_history : pd.DataFrame
            Historical market data
        L : int
            Start of stress period (days)
        H : int
            End of stress period (days)
        portfolio_func : Optional[Callable]
            Portfolio valuation function. If None, use portfolio_history directly.
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with historical losses and dates
        """
        n_days = len(market_history)
        losses = []
        dates = []
        
        # Iterate so that t+L is within bounds (avoid out-of-bounds indexing)
        for t in range(H, n_days - L):
            # Portfolio value at time t
            if portfolio_func is not None:
                portfolio_t = portfolio_func(market_history.iloc[t])
            else:
                # Prefer explicit 'portfolio_value' column if present
                if 'portfolio_value' in portfolio_history.columns:
                    portfolio_t = portfolio_history.iloc[t]['portfolio_value']
                else:
                    portfolio_t = portfolio_history.iloc[t, 0]

            # Portfolio value at time t+L
            if portfolio_func is not None:
                portfolio_t_L = portfolio_func(market_history.iloc[t + L])
            else:
                if 'portfolio_value' in portfolio_history.columns:
                    portfolio_t_L = portfolio_history.iloc[t + L]['portfolio_value']
                else:
                    portfolio_t_L = portfolio_history.iloc[t + L, 0]

            # Loss from t to t+L over H days
            loss_t_L_H = portfolio_t - portfolio_t_L

            losses.append(loss_t_L_H)
            # Prefer explicit 'date' column if present in market_history, otherwise use the index
            if 'date' in market_history.columns:
                dates.append(market_history.iloc[t]['date'])
            else:
                dates.append(market_history.index[t])
        
        loss_df = pd.DataFrame({
            'date': dates,
            'loss': losses,
            'L': L,
            'H': H
        })
        
        self.loss_data = loss_df
        return loss_df
    
    def categorize_losses(self, loss_df: Optional[pd.DataFrame] = None,
                         n_categories: int = 3,
                         category_boundaries: Optional[List[float]] = None,
                         include_risk_factor: bool = True,
                         risk_factor_data: Optional[pd.DataFrame] = None) -> Dict:
        """
        Categorize historical losses into J categories.
        
        Parameters:
        -----------
        loss_df : Optional[pd.DataFrame]
            Historical loss data. If None, use self.loss_data
        n_categories : int
            Number of categories
        category_boundaries : Optional[List[float]]
            Custom category boundaries
        include_risk_factor : bool
            Whether to include risk factor in categorization
        risk_factor_data : Optional[pd.DataFrame]
            Risk factor data for categorization
            
        Returns:
        --------
        Dict
            Dictionary containing categorized losses and statistics
        """
        if loss_df is None:
            if self.loss_data is None:
                raise ValueError("No loss data available")
            loss_df = self.loss_data
        
        losses = loss_df['loss'].values

        # Handle empty loss data gracefully
        if len(losses) == 0:
            category_losses = [np.array([]) for _ in range(n_categories)]
            category_stats = {j: {'mean': 0.0, 'std': 0.0, 'count': 0, 'losses': np.array([])} for j in range(n_categories)}
            return {
                'categories': np.array([], dtype=int),
                'category_losses': category_losses,
                'category_stats': category_stats,
                'boundaries': np.array([]),
                'loss_df': loss_df.copy()
            }

        # Define category boundaries
        if category_boundaries is None:
            quantiles = np.linspace(0, 1, n_categories + 1)
            category_boundaries = np.quantile(losses, quantiles)
        
        # Categorize losses
        categories = np.zeros(len(losses), dtype=int)
        category_losses = []
        
        for j in range(n_categories):
            lower_bound = category_boundaries[j]
            upper_bound = category_boundaries[j + 1]
            
            mask = (losses >= lower_bound) & (losses < upper_bound)
            if j == n_categories - 1:  # Include upper bound for last category
                mask = (losses >= lower_bound) & (losses <= upper_bound)
            
            categories[mask] = j
            category_losses.append(losses[mask])
        
        # Compute category statistics
        category_stats = {}
        for j in range(n_categories):
            if len(category_losses[j]) > 0:
                category_stats[j] = {
                    'mean': np.mean(category_losses[j]),
                    'std': np.std(category_losses[j]),
                    'count': len(category_losses[j]),
                    'losses': category_losses[j]
                }
            else:
                category_stats[j] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'count': 0,
                    'losses': np.array([])
                }
        
        result = {
            'categories': categories,
            'category_losses': category_losses,
            'category_stats': category_stats,
            'boundaries': category_boundaries,
            'loss_df': loss_df.copy()
        }
        
        # Add risk factor categorization if requested
        if include_risk_factor and risk_factor_data is not None:
            result['risk_factor_categories'] = self._categorize_with_risk_factor(
                loss_df, risk_factor_data, categories
            )
        
        self.category_stats = category_stats
        return result
    
    def _categorize_with_risk_factor(self, loss_df: pd.DataFrame,
                                   risk_factor_data: pd.DataFrame,
                                   base_categories: np.ndarray) -> Dict:
        """
        Categorize losses including risk factor information.
        
        Parameters:
        -----------
        loss_df : pd.DataFrame
            Loss data
        risk_factor_data : pd.DataFrame
            Risk factor data
        base_categories : np.ndarray
            Base loss categories
            
        Returns:
        --------
        Dict
            Enhanced categorization with risk factors
        """
        # Attach base categories to loss_df so we can align them after merging
        left = loss_df.copy()
        left = left.reset_index(drop=True)
        left['base_category'] = np.asarray(base_categories)
        right = risk_factor_data.copy()
        if 'date' not in left.columns and left.index.name == 'date':
            left = left.reset_index()
        if 'date' not in right.columns and right.index.name == 'date':
            right = right.reset_index()

        if 'date' in left.columns:
            left['date'] = pd.to_datetime(left['date'])
        if 'date' in right.columns:
            right['date'] = pd.to_datetime(right['date'])

        # Avoid ambiguity when both a 'date' column and an index named 'date' exist
        if left.index.name == 'date':
            left = left.reset_index(drop=True)
        if right.index.name == 'date':
            right = right.reset_index(drop=True)

        aligned_data = left.merge(right, on='date', how='inner')

        # Create risk factor categories (e.g., rate increase/decrease)
        # Determine risk factor column (first non-date column from right)
        rf_cols = [c for c in aligned_data.columns if c not in ['date', 'loss', 'L', 'H', 'base_category']]
        if len(rf_cols) == 0:
            risk_factor_values = np.array([])
            risk_factor_categories = np.array([])
        else:
            risk_factor_col = rf_cols[0]
            risk_factor_values = aligned_data[risk_factor_col].values

            # Categorize risk factor (e.g., above/below median)
            median_rf = np.median(risk_factor_values) if len(risk_factor_values) > 0 else 0.0
            risk_factor_categories = (risk_factor_values > median_rf).astype(int)

        # Combine loss base categories (aligned) and risk factor categories
        if 'base_category' in aligned_data.columns and len(risk_factor_categories) == len(aligned_data):
            combined_categories = aligned_data['base_category'].values * 2 + risk_factor_categories
        else:
            combined_categories = np.array([])

        return {
            'risk_factor_categories': risk_factor_categories,
            'combined_categories': combined_categories,
            'aligned_data': aligned_data
        }
    
    def fit_bivariate_distributions(self, loss_df: pd.DataFrame,
                                  risk_factor_data: pd.DataFrame,
                                  categories: np.ndarray) -> Dict:
        """
        Fit bivariate normal distributions for each category.
        
        Parameters:
        -----------
        loss_df : pd.DataFrame
            Loss data
        risk_factor_data : pd.DataFrame
            Risk factor data
        categories : np.ndarray
            Loss categories
            
        Returns:
        --------
        Dict
            Dictionary containing fitted bivariate parameters for each category
        """
        # Align data - ensure 'date' is a column in both frames to avoid ambiguity
        # Attach categories to loss_df so they stay aligned after the merge
        left = loss_df.copy().reset_index(drop=True)
        left['category'] = np.asarray(categories)
        right = risk_factor_data.copy()

        # Ensure 'date' is a column on both sides (reset index only if it is not already a column)
        if 'date' not in left.columns and left.index.name == 'date':
            left = left.reset_index()
        if 'date' not in right.columns and right.index.name == 'date':
            right = right.reset_index()

        # Coerce both sides to datetimes where possible to avoid dtype mismatch
        if 'date' in left.columns:
            left['date'] = pd.to_datetime(left['date'])
        if 'date' in right.columns:
            right['date'] = pd.to_datetime(right['date'])

        # Avoid ambiguity when both a 'date' column and an index named 'date' exist
        if left.index.name == 'date':
            left = left.reset_index(drop=True)
        if right.index.name == 'date':
            right = right.reset_index(drop=True)

        aligned_data = left.merge(right, on='date', how='inner')

        bivariate_params = {}
        unique_categories = np.unique(categories)

        for j in unique_categories:
            # Select rows from aligned_data that belong to this category
            sel = aligned_data[aligned_data['category'] == j]
            if len(sel) > 1:  # Need at least 2 observations
                category_losses = sel['loss'].values
                # Determine risk factor column (first non-date/non-loss column from right)
                rf_cols = [c for c in sel.columns if c not in ['date', 'loss', 'L', 'H', 'category']]
                if len(rf_cols) == 0:
                    category_rf = np.zeros(len(sel))
                else:
                    category_rf = sel[rf_cols[0]].values

                # Fit bivariate normal
                data_matrix = np.column_stack([category_losses, category_rf])
                mean = np.mean(data_matrix, axis=0)
                cov_matrix = np.cov(data_matrix.T)

                # Ensure positive definite covariance
                cov_matrix = self._ensure_positive_definite(cov_matrix)

                bivariate_params[j] = {
                    'mean': mean,
                    'cov': cov_matrix,
                    'precision': np.linalg.inv(cov_matrix),
                    'count': len(sel)
                }
            else:
                # Not enough data for fitting
                bivariate_params[j] = {
                    'mean': np.array([0.0, 0.0]),
                    'cov': np.eye(2),
                    'precision': np.eye(2),
                    'count': len(sel)
                }
        
        self.bivariate_params = bivariate_params
        return bivariate_params
    
    def _ensure_positive_definite(self, matrix: np.ndarray, min_eigenval: float = 1e-8) -> np.ndarray:
        """Ensure matrix is positive definite."""
        eigenvals, eigenvecs = np.linalg.eigh(matrix)
        eigenvals = np.maximum(eigenvals, min_eigenval)
        return eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    
    def compute_loss_probability(self, target_loss: float, x_t: np.ndarray) -> float:
        """
        Compute p(Loss_{t,L,H} = L*) per Equation (34).
        
        Parameters:
        -----------
        target_loss : float
            Target loss level L*
        x_t : np.ndarray
            Current market conditions
            
        Returns:
        --------
        float
            Probability of target loss
        """
        # Get category probabilities. If a VaR predictor is available use it;
        # otherwise fall back to empirical category frequencies (if available)
        if self.var_predictor is not None:
            # Get cluster probabilities
            q_pred = self.var_predictor.compute_q_pred(x_t)
            # Get category probabilities
            p_dt = self.var_predictor.compute_p_dt(q_pred)
        else:
            # If no predictor is available, ensure we have empirical statistics to use
            if (self.category_stats is None or len(self.category_stats) == 0) and (self.bivariate_params is None or len(self.bivariate_params) == 0):
                raise ValueError("No VaR predictor or empirical category statistics available to compute loss probability")

            # Fall back to empirical frequencies from category_stats or bivariate_params
            if self.category_stats is not None and len(self.category_stats) > 0:
                max_j = max(self.category_stats.keys())
                p_dt = np.zeros(max_j + 1)
                total = sum(self.category_stats[j]['count'] for j in self.category_stats)
                if total > 0:
                    for j in self.category_stats:
                        p_dt[j] = self.category_stats[j]['count'] / total
                else:
                    # uniform fallback
                    p_dt = np.ones(len(self.category_stats)) / max(1, len(self.category_stats))
            elif self.bivariate_params is not None and len(self.bivariate_params) > 0:
                max_j = max(self.bivariate_params.keys())
                p_dt = np.zeros(max_j + 1)
                total = sum(self.bivariate_params[j]['count'] for j in self.bivariate_params)
                if total > 0:
                    for j in self.bivariate_params:
                        p_dt[j] = self.bivariate_params[j]['count'] / total
                else:
                    p_dt = np.ones(len(self.bivariate_params)) / max(1, len(self.bivariate_params))
            else:
                # As a last resort assume a single category with probability 1
                p_dt = np.array([1.0])
        
        # Compute weighted probability of target loss
        total_prob = 0.0
        
        for j, prob_j in enumerate(p_dt):
            if j in self.category_stats and self.category_stats[j]['count'] > 0:
                # Category j statistics
                mean_j = self.category_stats[j]['mean']
                std_j = self.category_stats[j]['std']

                if std_j > 0:
                    # Probability of target loss in category j
                    z_score = (target_loss - mean_j) / std_j
                    prob_loss_j = norm.pdf(z_score) / std_j

                    total_prob += prob_j * prob_loss_j
        
        return total_prob
    
    def find_target_loss(self, target_prob: float, x_t: np.ndarray,
                        loss_range: Tuple[float, float] = (-10.0, 10.0)) -> float:
        """
        Find target loss L* for given probability p*.
        
        Parameters:
        -----------
        target_prob : float
            Target probability p*
        x_t : np.ndarray
            Current market conditions
        loss_range : Tuple[float, float]
            Range to search for target loss
            
        Returns:
        --------
        float
            Target loss L*
        """
        def objective(loss):
            prob = self.compute_loss_probability(loss, x_t)
            return (prob - target_prob) ** 2
        
        result = minimize_scalar(objective, bounds=loss_range, method='bounded')
        return result.x
    
    def compute_conditional_risk_factor_expectation(self, target_loss: float,
                                                  x_t: np.ndarray,
                                                  risk_factor_index: int = 0) -> float:
        """
        Compute E{RF_i | L*} using Equations (35) and (36).
        
        Parameters:
        -----------
        target_loss : float
            Target loss level L*
        x_t : np.ndarray
            Current market conditions
        risk_factor_index : int
            Index of risk factor to compute expectation for
            
        Returns:
        --------
        float
            Expected risk factor shift
        """
        # Get category probabilities. If a VaR predictor is available use it;
        # otherwise fall back to empirical frequencies (as in compute_loss_probability).
        if self.var_predictor is not None:
            q_pred = self.var_predictor.compute_q_pred(x_t)
            p_dt = self.var_predictor.compute_p_dt(q_pred)
        else:
            # If no predictor or empirical stats available, raise error as caller expects
            if (self.category_stats is None or len(self.category_stats) == 0) and (self.bivariate_params is None or len(self.bivariate_params) == 0):
                raise ValueError("No VaR predictor or empirical statistics available to compute conditional expectation")

            if self.category_stats is not None and len(self.category_stats) > 0:
                max_j = max(self.category_stats.keys())
                p_dt = np.zeros(max_j + 1)
                total = sum(self.category_stats[j]['count'] for j in self.category_stats)
                if total > 0:
                    for j in self.category_stats:
                        p_dt[j] = self.category_stats[j]['count'] / total
                else:
                    p_dt = np.ones(len(self.category_stats)) / max(1, len(self.category_stats))
            elif self.bivariate_params is not None and len(self.bivariate_params) > 0:
                max_j = max(self.bivariate_params.keys())
                p_dt = np.zeros(max_j + 1)
                total = sum(self.bivariate_params[j]['count'] for j in self.bivariate_params)
                if total > 0:
                    for j in self.bivariate_params:
                        p_dt[j] = self.bivariate_params[j]['count'] / total
                else:
                    p_dt = np.ones(len(self.bivariate_params)) / max(1, len(self.bivariate_params))
            else:
                p_dt = np.array([1.0])

        total_expectation = 0.0
        total_weight = 0.0

        for j, prob_j in enumerate(p_dt):
            if self.bivariate_params is None or j not in self.bivariate_params:
                continue
            if self.bivariate_params[j]['count'] <= 0:
                continue

            params = self.bivariate_params[j]
            mean = params['mean']
            precision = params['precision']

            # Conditional expectation for bivariate normal
            # E[Y|X=x] ≈ μ_Y + Σ_XY * Σ_XX^(-1) * (target_loss - μ_X)
            loss_mean = mean[0]
            rf_mean = mean[1]

            # Handle precision->cov conversion safely
            try:
                cov = np.linalg.inv(precision)
                cov_XX = cov[0, 0]
                cov_XY = cov[0, 1]
            except Exception:
                # Fallback to small values if precision is degenerate
                cov_XX = 1.0
                cov_XY = 0.0

            if cov_XX != 0:
                conditional_expectation = rf_mean + (cov_XY / cov_XX) * (target_loss - loss_mean)
            else:
                conditional_expectation = rf_mean

            total_expectation += prob_j * conditional_expectation
            total_weight += prob_j

        if total_weight > 0:
            return total_expectation / total_weight
        else:
            return 0.0
    
    def design_stress_scenario(self, x_t: np.ndarray, target_prob: float = 0.01,
                             risk_factor_names: Optional[List[str]] = None,
                             constrained: bool = True) -> Dict:
        """
        Design complete stress scenario.
        
        Parameters:
        -----------
        x_t : np.ndarray
            Current market conditions
        target_prob : float
            Target probability (e.g., 0.01 for 99% stress scenario)
        risk_factor_names : Optional[List[str]]
            Names of risk factors
        constrained : bool
            Whether to use constrained scenario (eligible end dates)
            
        Returns:
        --------
        Dict
            Complete stress scenario design
        """
        # Find target loss
        target_loss = self.find_target_loss(target_prob, x_t)
        
        # Compute conditional risk factor expectations
        risk_factor_expectations = []
        if risk_factor_names is None:
            risk_factor_names = [f'RF_{i}' for i in range(len(x_t))]
        
        for i in range(len(x_t)):
            expectation = self.compute_conditional_risk_factor_expectation(target_loss, x_t, i)
            risk_factor_expectations.append(expectation)
        
        # Compute scenario shocks
        scenario_shocks = np.array(risk_factor_expectations) - x_t
        
        scenario = {
            'target_loss': target_loss,
            'target_probability': target_prob,
            'risk_factor_expectations': risk_factor_expectations,
            'scenario_shocks': scenario_shocks,
            'risk_factor_names': risk_factor_names,
            'constrained': constrained
        }
        
        # Add eligible dates if constrained
        if constrained and self.eligible_dates is not None:
            scenario['eligible_dates'] = self.eligible_dates
        
        return scenario
    
    def set_eligible_dates(self, eligible_dates: List) -> None:
        """
        Set eligible end dates for constrained scenarios.
        
        Parameters:
        -----------
        eligible_dates : List
            List of eligible end dates
        """
        self.eligible_dates = eligible_dates
    
    def compute_scenario_loss(self, scenario: Dict, portfolio_func: Callable,
                            base_market_conditions: np.ndarray) -> float:
        """
        Compute actual portfolio loss under stress scenario.
        
        Parameters:
        -----------
        scenario : Dict
            Stress scenario design
        portfolio_func : Callable
            Portfolio valuation function
        base_market_conditions : np.ndarray
            Base market conditions
            
        Returns:
        --------
        float
            Computed portfolio loss
        """
        # Convert base_market_conditions to numeric vector (drop non-numeric like timestamps)
        def _to_numeric_array(arr):
            # If pandas Series, try to select numeric dtypes
            if hasattr(arr, 'select_dtypes'):
                numeric = arr.select_dtypes(include=[np.number])
                if len(numeric.columns) > 0:
                    return numeric.values if hasattr(numeric, 'values') else np.asarray(numeric)
            # Otherwise, attempt to coerce element-wise
            numeric = []
            for v in np.asarray(arr):
                try:
                    numeric.append(float(v))
                except Exception:
                    continue
            return np.array(numeric)

        shocks = np.asarray(scenario.get('scenario_shocks', []))

        # If input is a pandas Series (row from DataFrame), preserve labels and map numeric entries
        if isinstance(base_market_conditions, pd.Series):
            base_series = base_market_conditions
            # Coerce to numeric where possible; non-numeric become NaN
            numeric_arr = pd.to_numeric(base_series, errors='coerce').values
            numeric_mask = ~np.isnan(numeric_arr)
            base_vec = numeric_arr[numeric_mask]

            if base_vec.shape[0] != shocks.shape[0]:
                raise ValueError(f"Shape mismatch between base market conditions ({base_vec.shape[0]}) and scenario shocks ({shocks.shape[0]})")

            stressed_vec = base_vec + shocks

            stressed_series = base_series.copy()
            # Assign stressed values back into numeric positions
            positions = np.where(numeric_mask)[0]
            for i, pos in enumerate(positions[: len(stressed_vec)]):
                stressed_series.iloc[pos] = stressed_vec[i]

            base_value = portfolio_func(base_series)
            stressed_value = portfolio_func(stressed_series)
        else:
            # Fallback: coerce to numeric array and operate element-wise
            base_vec = _to_numeric_array(base_market_conditions)
            if base_vec.shape[0] != shocks.shape[0]:
                raise ValueError(f"Shape mismatch between base market conditions ({base_vec.shape[0]}) and scenario shocks ({shocks.shape[0]})")

            stressed_vec = base_vec + shocks
            # Convert to pandas Series so portfolio_func that expects Series works
            base_series = pd.Series(base_vec)
            stressed_series = pd.Series(stressed_vec)
            base_value = portfolio_func(base_series)
            stressed_value = portfolio_func(stressed_series)
        
        # Compute loss
        scenario_loss = base_value - stressed_value
        
        return scenario_loss
    
    def backtest_scenarios(self, scenarios: List[Dict], portfolio_func: Callable,
                         market_history: pd.DataFrame,
                         portfolio_history: Optional[pd.DataFrame] = None) -> Dict:
        """
        Backtest stress scenarios against historical data.
        
        Parameters:
        -----------
        scenarios : List[Dict]
            List of stress scenarios
        portfolio_func : Callable
            Portfolio valuation function
        market_history : pd.DataFrame
            Historical market data
        portfolio_history : Optional[pd.DataFrame]
            Historical portfolio data
            
        Returns:
        --------
        Dict
            Backtesting results
        """
        results = {}
        
        for i, scenario in enumerate(scenarios):
            scenario_name = f"Scenario_{i+1}"
            
            # Compute scenario losses for each historical period
            scenario_losses = []
            
            for t in range(len(market_history)):
                # Pass the row as a Series so portfolio_func can index by column name
                market_t = market_history.iloc[t]
                scenario_loss = self.compute_scenario_loss(scenario, portfolio_func, market_t)
                scenario_losses.append(scenario_loss)
            
            # Compare with actual losses if available
            if portfolio_history is not None:
                # Coerce scenario_losses and actual_losses to numeric arrays (drop/convert non-numeric)
                scenario_series = pd.to_numeric(pd.Series(scenario_losses), errors='coerce')
                actual_series = pd.to_numeric(pd.Series(portfolio_history.iloc[:, 0].diff().values[1:]), errors='coerce')

                # Align lengths
                min_len = min(len(scenario_series) - 1, len(actual_series))
                if min_len > 1:
                    s_arr = scenario_series.iloc[1:1 + min_len].astype(float).values
                    a_arr = actual_series.iloc[:min_len].astype(float).values
                    # Only compute correlation if arrays contain finite numbers
                    mask = np.isfinite(s_arr) & np.isfinite(a_arr)
                    if np.sum(mask) > 1:
                        correlation = np.corrcoef(s_arr[mask], a_arr[mask])[0, 1]
                    else:
                        correlation = None
                else:
                    correlation = None
            else:
                correlation = None
            
            results[scenario_name] = {
                'scenario': scenario,
                'scenario_losses': scenario_losses,
                'mean_loss': np.mean(scenario_losses),
                'std_loss': np.std(scenario_losses),
                'max_loss': np.max(scenario_losses),
                'correlation_with_actual': correlation
            }
        
        return results
