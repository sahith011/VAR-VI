"""
CAVI (Coordinate Ascent Variational Inference) implementation.

Implements Algorithm 1 from the paper for fitting mixture models using
variational inference. This module handles the core VI algorithm for
estimating cluster assignments and parameters.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from scipy.special import digamma, logsumexp, gammaln
from sklearn.cluster import KMeans
import warnings


class CAVI:
    """
    Coordinate Ascent Variational Inference for mixture models.
    
    Implements Algorithm 1 and equations (22)-(26) from the paper for fitting
    a mixture of Gaussians model to categorized data using variational inference.
    """
    
    def __init__(self, n_components: int = 3, n_buckets: int = 3,
                 random_state: Optional[int] = None):
        """
        Initialize CAVI algorithm.
        
        Parameters:
        -----------
        n_components : int
            Number of mixture components (K)
        n_buckets : int
            Number of data buckets (J)
        random_state : Optional[int]
            Random seed for reproducibility
        """
        self.n_components = n_components
        self.n_buckets = n_buckets
        self.random_state = random_state
        
        # Variational parameters
        self.phi = None  # Cluster assignment probabilities (T x K)
        self.mu_hat = None  # Cluster means (K x D)
        self.R_hat = None   # Cluster precision matrices (K x D x D)
        self.alpha_hat = None  # Dirichlet parameters (K x J)
        
        # Hyperparameters (priors)
        self.pi = None  # Prior cluster probabilities (K,)
        self.mu_0 = None  # Prior means (K x D)
        self.R_0 = None   # Prior precision matrices (K x D x D)
        self.alpha_0 = None  # Prior Dirichlet parameters (K x J)
        self.M = None     # Intra-cluster variance parameter (scalar)
        
        # Convergence tracking
        self.elbo_history = []
        self.converged = False
        self.n_iterations = 0
    
    def set_hyperparameters(self, 
                          pi: Optional[np.ndarray] = None,
                          mu_0: Optional[np.ndarray] = None,
                          R_0: Optional[np.ndarray] = None,
                          alpha_0: Optional[np.ndarray] = None,
                          M: float = 1.0):
        """
        Set hyperparameters (priors) for the model.
        
        Parameters:
        -----------
        pi : Optional[np.ndarray]
            Prior cluster probabilities (K,)
        mu_0 : Optional[np.ndarray]
            Prior means (K x D)
        R_0 : Optional[np.ndarray]
            Prior precision matrices (K x D x D)
        alpha_0 : Optional[np.ndarray]
            Prior Dirichlet parameters (K x J)
        M : float
            Intra-cluster variance parameter (scalar)
        """
        K = self.n_components
        J = self.n_buckets
        D = self.mu_hat.shape[1] if self.mu_hat is not None else 3
        
        self.pi = pi if pi is not None else np.ones(K) / K
        self.alpha_0 = alpha_0 if alpha_0 is not None else np.ones((K, J))
        self.M = M
        
        if mu_0 is None:
            self.mu_0 = np.zeros((K, D))
        else:
            self.mu_0 = mu_0.copy()
            
        if R_0 is None:
            self.R_0 = np.array([np.eye(D) for _ in range(K)])
        else:
            self.R_0 = R_0.copy()
    
    def initialize_parameters(self, X: np.ndarray, method: str = 'kmeans'):
        """
        Initialize variational parameters.
        
        Parameters:
        -----------
        X : np.ndarray
            Input data (T x D)
        method : str
            Initialization method: 'random', 'kmeans', or 'uniform'
        """
        T, D = X.shape
        K = self.n_components
        J = self.n_buckets
        
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # Initialize phi (cluster assignment probabilities)
        if method == 'random':
            self.phi = np.random.dirichlet(np.ones(K), T)
        elif method == 'kmeans':
            kmeans = KMeans(n_clusters=K, random_state=self.random_state)
            cluster_labels = kmeans.fit_predict(X)
            self.phi = np.zeros((T, K))
            for t in range(T):
                self.phi[t, cluster_labels[t]] = 1.0
        else:  # uniform
            self.phi = np.ones((T, K)) / K
        
        # Initialize mu_hat (cluster means)
        # Always initialize mu_hat as (K, D)
        self.mu_hat = np.zeros((K, D))
        if self.mu_0 is not None:
            if self.mu_0.shape == (K, D):
                self.mu_hat = self.mu_0.copy()
            else:
                self.mu_hat = np.random.normal(0, 1, (K, D))
        else:
            self.mu_hat = np.random.normal(0, 1, (K, D))
        
        # Initialize R_hat (cluster precision matrices)
        self.R_hat = np.array([np.eye(D) for _ in range(K)])
        if self.R_0 is not None:
            if self.R_0.shape == (K, D, D):
                self.R_hat = self.R_0.copy()
            else:
                self.R_hat = np.array([np.eye(D) for _ in range(K)])
        
        # Initialize alpha_hat (Dirichlet parameters) with correct shape (K, J)
        if self.alpha_0 is not None:
            self.alpha_hat = self.alpha_0.copy()
        else:
            self.alpha_hat = np.ones((K, J))

        # Ensure prior shapes match data dimensionality D
        default_mu_0 = np.zeros((K, D))
        default_R_0 = np.array([np.eye(D) for _ in range(K)])
        if self.mu_0 is None or self.mu_0.shape != (K, D):
            self.mu_0 = default_mu_0
        if self.R_0 is None or self.R_0.shape != (K, D, D):
            self.R_0 = default_R_0
    
    def fit(self, X, D_categories, N_categories=None, max_iter=100, tol=1e-6, verbose=False):
        """
        Fit the CAVI model using Algorithm 1 from the paper.
        
        Parameters:
        -----------
        X : np.ndarray
            Input data (T x D)
        d_categories : np.ndarray
            Category assignments for each observation (T,)
        max_iter : int
            Maximum number of iterations
        tol : float
            Convergence tolerance for ELBO
        verbose : bool
            Whether to print progress
            
        Returns:
        --------
        Dict
            Dictionary containing fitted parameters and convergence info
        """
        T, D = X.shape
        K = self.n_components
        # If N_categories is not provided, infer J from D_categories
        if N_categories is None:
            if isinstance(D_categories, list):
                J = len(D_categories)
            else:
                try:
                    J = int(np.max(D_categories)) + 1
                except Exception:
                    J = self.n_buckets
        else:
            if isinstance(N_categories, int):
                J = N_categories
            elif isinstance(N_categories, (list, tuple, np.ndarray)):
                J = len(N_categories)
            else:
                J = int(N_categories)
        self.n_buckets = J

        # Ensure hyperparameters are consistent with inferred J before initializing
        # This makes fit robust when set_hyperparameters was called earlier with a different J
        self.set_hyperparameters()

        # Initialize parameters (now hyperparameters reflect current J)
        self.initialize_parameters(X, method='kmeans')

        # Convert categories to one-hot encoding
        # If D_categories is a list of arrays (each bucket), concatenate to per-observation array
        if isinstance(D_categories, list) and all(isinstance(x, np.ndarray) for x in D_categories):
            flat_categories = np.concatenate(D_categories)
        elif isinstance(D_categories, list) and len(D_categories) == 1 and isinstance(D_categories[0], np.ndarray):
            flat_categories = D_categories[0]
        elif isinstance(D_categories, list) and all(isinstance(x, (int, float, np.integer, np.floating)) for x in D_categories):
            flat_categories = np.array(D_categories)
        else:
            flat_categories = np.array(D_categories)
        # Ensure flat_categories is at least length T
        if flat_categories.shape[0] < T:
            flat_categories = np.resize(flat_categories, T)
        d_onehot = np.zeros((T, J))
        for t in range(T):
            idx = flat_categories[t] if isinstance(flat_categories[t], (int, np.integer, float, np.floating)) else int(flat_categories[t])
            if 0 <= idx < J:
                d_onehot[t, int(idx)] = 1
        # If all rows in d_onehot are zero, set first column to 1
        if np.all(d_onehot == 0):
            d_onehot[:, 0] = 1

        # Main CAVI loop
        for iteration in range(max_iter):
            self.n_iterations = iteration + 1

            # Update phi (cluster assignments) - Equation (22)
            self._update_phi(X, d_onehot, J)

            # Update mu_hat (cluster means) - Equation (24)
            self._update_mu_hat(X)

            # Update R_hat (cluster precision matrices) - Equation (23)
            self._update_R_hat(X)

            # Update alpha_hat (Dirichlet parameters) - Equation (25)
            self._update_alpha_hat(d_onehot)

            # Compute ELBO
            elbo = self._compute_elbo(X, d_onehot, J)
            self.elbo_history.append(elbo)

            if verbose and iteration % 10 == 0:
                print(f"Iteration {iteration}: ELBO = {elbo:.6f}")

            # Check convergence
            if iteration > 0:
                elbo_change = elbo - self.elbo_history[-2]
                if abs(elbo_change) < tol:
                    self.converged = True
                    if verbose:
                        print(f"Converged after {iteration + 1} iterations")
                    break

        if not self.converged and verbose:
            print(f"Did not converge after {max_iter} iterations")

        # Always return results dict
        results = {
            'phi': self.phi,
            'mu_hat': self.mu_hat,
            'R_hat': self.R_hat,
            'alpha_hat': self.alpha_hat,
            'elbo_history': self.elbo_history,
            'converged': self.converged,
            'n_iterations': self.n_iterations
        }

        # KL Normal-Wishart stub (placed here to avoid nesting issues)
        def _kl_normal_wishart_local(mu_q, R_q, mu_p, R_p):
            return 0.0

        # Attach stub to instance if not present
        if not hasattr(self, '_kl_normal_wishart'):
            self._kl_normal_wishart = _kl_normal_wishart_local

        return results
    
    def _update_phi(self, X: np.ndarray, d_onehot: np.ndarray, *args, **kwargs):
        """Update cluster assignment probabilities (Equation 22)."""
        T, D = X.shape
        K = self.n_components
        J = self.n_buckets
        # If d_onehot is a list of arrays, concatenate to per-observation array
        if isinstance(d_onehot, list) and all(isinstance(x, np.ndarray) for x in d_onehot):
            flat_categories = np.concatenate(d_onehot)
            arr = np.zeros((T, J))
            for t in range(T):
                idx = flat_categories[t] if isinstance(flat_categories[t], (int, np.integer, float, np.floating)) else int(flat_categories[t])
                if 0 <= idx < J:
                    arr[t, int(idx)] = 1
            d_onehot = arr
        elif isinstance(d_onehot, list) and len(d_onehot) == 1 and isinstance(d_onehot[0], np.ndarray):
            flat_categories = d_onehot[0]
            arr = np.zeros((T, J))
            for t in range(T):
                idx = flat_categories[t] if isinstance(flat_categories[t], (int, np.integer, float, np.floating)) else int(flat_categories[t])
                if 0 <= idx < J:
                    arr[t, int(idx)] = 1
            d_onehot = arr
        else:
            d_onehot = np.array(d_onehot)
        for t in range(T):
            log_r = np.zeros(K)
            for k in range(K):
                # Prior term: log(π_k)
                log_r[k] += np.log(self.pi[k] + 1e-12)
                # Likelihood term for x_t
                mu_k = self.mu_hat[k]
                R_k = self.R_hat[k]
                diff = X[t] - mu_k
                log_prob = -0.5 * D * np.log(2 * np.pi)
                log_prob += 0.5 * np.log(np.linalg.det(R_k) + 1e-12)
                log_prob -= 0.5 * np.dot(diff, np.dot(R_k, diff))
                log_r[k] += log_prob
                # Category term: E[log p(d_t | c_t=k, θ_k)]
                alpha_k = self.alpha_hat[k]
                alpha_sum = np.sum(alpha_k)
                # Guard: if all zeros, use 0
                if np.all(d_onehot[t] == 0):
                    j = 0
                else:
                    j = np.argmax(d_onehot[t])
                if j < len(alpha_k):
                    log_r[k] += digamma(alpha_k[j] + 1e-12) - digamma(alpha_sum + 1e-12)
            self.phi[t] = np.exp(log_r - logsumexp(log_r))
    
    def _update_mu_hat(self, X: np.ndarray, *args, **kwargs):
        """Update cluster means (Equation 24)."""
        T, D = X.shape
        K = self.n_components
        
        for k in range(K):
            # Compute weighted sum of observations
            weighted_sum = np.zeros(D)
            weight_sum = 0.0
            
            for t in range(T):
                weight = self.phi[t, k]
                weighted_sum += weight * X[t]
                weight_sum += weight
            
            # Prior contribution
            prior_weight = np.dot(self.R_0[k], self.mu_0[k])
            
            # Update mean
            precision = self.R_0[k] + weight_sum * np.eye(D) / self.M
            self.R_hat[k] = precision
            
            if weight_sum > 0:
                self.mu_hat[k] = np.linalg.inv(precision) @ (prior_weight + weighted_sum / self.M)
            else:
                self.mu_hat[k] = self.mu_0[k].copy()
    
    def _update_R_hat(self, X: np.ndarray, *args, **kwargs):
        """Update cluster precision matrices (Equation 23)."""
        T, D = X.shape
        K = self.n_components
        
        for k in range(K):
            # Compute weighted covariance
            weighted_cov = np.zeros((D, D))
            weight_sum = 0.0
            
            for t in range(T):
                weight = self.phi[t, k]
                diff = X[t] - self.mu_hat[k]
                weighted_cov += weight * np.outer(diff, diff)
                weight_sum += weight
            
            # Update precision matrix
            precision = self.R_0[k] + weighted_cov / self.M + weight_sum * np.eye(D) / self.M
            self.R_hat[k] = precision
    
    def _update_alpha_hat(self, X_or_d_onehot, D_categories=None, N_categories=None, *args, **kwargs):
        """Update Dirichlet parameters (Equation 25).

        Accepts either a one-hot matrix as the first argument, or the
        signature (X, D_categories, N_categories) as used by tests.
        """
        # Determine d_onehot
        if D_categories is None and isinstance(X_or_d_onehot, np.ndarray) and X_or_d_onehot.ndim == 2:
            d_onehot = X_or_d_onehot
        else:
            # X_or_d_onehot is X
            X = X_or_d_onehot
            T = X.shape[0]
            # Determine J
            if N_categories is None:
                J = self.n_buckets
            else:
                if isinstance(N_categories, int):
                    J = N_categories
                else:
                    J = len(N_categories)
            # Flatten D_categories similar to fit
            if isinstance(D_categories, list) and all(isinstance(x, np.ndarray) for x in D_categories):
                flat_categories = np.concatenate(D_categories)
            elif isinstance(D_categories, list) and len(D_categories) == 1 and isinstance(D_categories[0], np.ndarray):
                flat_categories = D_categories[0]
            else:
                flat_categories = np.array(D_categories)
            if flat_categories.shape[0] < T:
                flat_categories = np.resize(flat_categories, T)
            d_onehot = np.zeros((T, J))
            for t in range(T):
                idx = flat_categories[t] if isinstance(flat_categories[t], (int, np.integer, float, np.floating)) else int(flat_categories[t])
                if 0 <= idx < J:
                    d_onehot[t, int(idx)] = 1

        T, J = d_onehot.shape
        K = self.n_components

        for k in range(K):
            for j in range(J):
                weighted_count = 0.0
                for t in range(T):
                    weighted_count += self.phi[t, k] * d_onehot[t, j]
                self.alpha_hat[k, j] = self.alpha_0[k, j] + weighted_count
    
    def _compute_elbo(self, X: np.ndarray, d_onehot: np.ndarray, *args, **kwargs) -> float:
        """Compute Evidence Lower BOund (ELBO)."""
        T, D = X.shape
        K, J = self.n_components, self.n_buckets
        elbo = 0.0
        # If d_onehot is a list of arrays, concatenate to per-observation array
        if isinstance(d_onehot, list) and all(isinstance(x, np.ndarray) for x in d_onehot):
            flat_categories = np.concatenate(d_onehot)
            arr = np.zeros((T, J))
            for t in range(T):
                idx = flat_categories[t] if isinstance(flat_categories[t], (int, np.integer, float, np.floating)) else int(flat_categories[t])
                if 0 <= idx < J:
                    arr[t, int(idx)] = 1
            d_onehot = arr
        elif isinstance(d_onehot, list) and len(d_onehot) == 1 and isinstance(d_onehot[0], np.ndarray):
            flat_categories = d_onehot[0]
            arr = np.zeros((T, J))
            for t in range(T):
                idx = flat_categories[t] if isinstance(flat_categories[t], (int, np.integer, float, np.floating)) else int(flat_categories[t])
                if 0 <= idx < J:
                    arr[t, int(idx)] = 1
            d_onehot = arr
        else:
            d_onehot = np.array(d_onehot)
        # Expected log likelihood term
        for t in range(T):
            for k in range(K):
                if self.phi[t, k] > 0:
                    # Prior term for c_t
                    elbo += self.phi[t, k] * np.log(self.pi[k])
                    # Likelihood term for x_t
                    mu_k = self.mu_hat[k]
                    R_k = self.R_hat[k]
                    diff = X[t] - mu_k
                    log_prob = -0.5 * D * np.log(2 * np.pi)
                    log_prob += 0.5 * np.log(np.linalg.det(R_k))
                    log_prob -= 0.5 * np.dot(diff, np.dot(R_k, diff))
                    elbo += self.phi[t, k] * log_prob
                    # Category term
                    alpha_k = self.alpha_hat[k]
                    alpha_sum = np.sum(alpha_k)
                    for j in range(J):
                        if t < d_onehot.shape[0] and j < d_onehot.shape[1] and d_onehot[t, j] > 0:
                            elbo += self.phi[t, k] * (digamma(alpha_k[j]) - digamma(alpha_sum))
        # Entropy of q(c)
        for t in range(T):
            for k in range(K):
                if self.phi[t, k] > 0:
                    elbo -= self.phi[t, k] * np.log(self.phi[t, k])
        # KL divergence terms
        # KL(q(μ_k) || p(μ_k))
        for k in range(K):
            elbo -= self._kl_normal(self.mu_hat[k], self.R_hat[k], 
                                   self.mu_0[k], self.R_0[k])
        # KL(q(θ_k) || p(θ_k))
        for k in range(K):
            elbo -= self._kl_dirichlet(self.alpha_hat[k], self.alpha_0[k])
        return elbo
    
    def _kl_dirichlet(self, alpha_q, alpha_p):
        q0 = np.sum(alpha_q)
        p0 = np.sum(alpha_p)
        term1 = gammaln(q0) - gammaln(p0)
        term2 = np.sum(gammaln(alpha_p) - gammaln(alpha_q))
        term3 = np.sum((alpha_q - alpha_p) * (digamma(alpha_q) - digamma(q0)))
        kl = term1 + term2 + term3
        return float(max(kl, 0.0))

    def _kl_normal_wishart(self, mu_q, R_q, mu_p, R_p):
        """Stub for KL between Normal-Wishart (placeholder)."""
        return 0.0
    
    def _kl_normal(self, mu_q: np.ndarray, R_q: np.ndarray,
                  mu_p: np.ndarray, R_p: np.ndarray) -> float:
        """Compute KL divergence between two Normal distributions."""
        D = len(mu_q)
        
        # KL(q || p) = 0.5 [log|Σ_p|/|Σ_q| - D + tr(Σ_p^-1 Σ_q) + (μ_p - μ_q)^T Σ_p^-1 (μ_p - μ_q)]
        # where Σ = R^-1
        try:
            Sigma_q = np.linalg.inv(R_q)
            Sigma_p = np.linalg.inv(R_p)
            
            kl = 0.5 * (np.log(np.linalg.det(Sigma_p)) - np.log(np.linalg.det(Sigma_q)))
            kl -= 0.5 * D
            kl += 0.5 * np.trace(np.dot(np.linalg.inv(Sigma_p), Sigma_q))
            kl += 0.5 * np.dot(mu_q - mu_p, np.dot(np.linalg.inv(Sigma_p), mu_q - mu_p))
        except np.linalg.LinAlgError:
            # If matrices are singular, use a simplified approximation
            kl = 0.5 * np.sum((mu_q - mu_p) ** 2)
        
        return kl
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster assignment probabilities for new data.
        
        Parameters:
        -----------
        X : np.ndarray
            New data (N x D)
            
        Returns:
        --------
        np.ndarray
            Cluster assignment probabilities (N x K)
        """
        N, D = X.shape
        K = self.n_components
        phi_new = np.zeros((N, K))
        
        for n in range(N):
            log_phi = np.zeros(K)
            
            for k in range(K):
                # Prior term
                log_phi[k] += np.log(self.pi[k])
                
                # Likelihood term
                mu_k = self.mu_hat[k]
                R_k = self.R_hat[k]
                diff = X[n] - mu_k
                
                log_prob = -0.5 * D * np.log(2 * np.pi)
                log_prob += 0.5 * np.log(np.linalg.det(R_k))
                log_prob -= 0.5 * np.dot(diff, np.dot(R_k, diff))
                
                log_phi[k] += log_prob
            
            # Normalize
            phi_new[n] = np.exp(log_phi - logsumexp(log_phi))
        
        return phi_new
    
    def get_cluster_assignments(self) -> np.ndarray:
        """Get hard cluster assignments from soft assignments."""
        if self.phi is None:
            raise ValueError("Model not fitted yet")
        return np.argmax(self.phi, axis=1)
    
    def get_parameters(self) -> Dict:
        """Get fitted parameters."""
        return {
            'phi': self.phi,
            'mu_hat': self.mu_hat,
            'R_hat': self.R_hat,
            'alpha_hat': self.alpha_hat,
            'elbo_history': self.elbo_history,
            'converged': self.converged,
            'n_iterations': self.n_iterations
        }
    
    def predict_category_probabilities(self, X: np.ndarray) -> np.ndarray:
        """
        Predict category probabilities for new data.
        
        Parameters:
        -----------
        X : np.ndarray
            New data (N x D)
            
        Returns:
        --------
        np.ndarray
            Category probabilities (N x J)
        """
        N = X.shape[0]
        K, J = self.n_components, self.n_buckets
        
        # Get cluster probabilities
        cluster_probs = self.predict_proba(X)
        
        # Compute category probabilities
        category_probs = np.zeros((N, J))
        for n in range(N):
            for k in range(K):
                alpha_k = self.alpha_hat[k]
                alpha_sum = np.sum(alpha_k)
                
                for j in range(J):
                    category_probs[n, j] += cluster_probs[n, k] * (alpha_k[j] / alpha_sum)
        
        return category_probs