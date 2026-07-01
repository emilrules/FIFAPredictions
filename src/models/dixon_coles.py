import math
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson
from typing import Dict, List, Tuple, Any

class DixonColesModel:
    def __init__(self):
        self.teams: List[str] = []
        self.attack_parameters: Dict[str, float] = {}
        self.defense_parameters: Dict[str, float] = {}
        self.home_advantage: float = 0.25
        self.rho: float = -0.05  # Dixon-Coles draw adjustment factor

    def _tau(self, x: int, y: int, lambda_val: float, mu_val: float, rho: float) -> float:
        """Dixon-Coles adjustment factor for low scoring matches (0-0, 1-1, 1-0, 0-1)."""
        if x == 0 and y == 0:
            return 1.0 - lambda_val * mu_val * rho
        elif x == 0 and y == 1:
            return 1.0 + lambda_val * rho
        elif x == 1 and y == 0:
            return 1.0 + mu_val * rho
        elif x == 1 and y == 1:
            return 1.0 - rho
        else:
            return 1.0

    def fit(self, matches: List[Dict[str, Any]], weights: np.ndarray = None) -> None:
        """
        Fits the Dixon-Coles parameters (attack, defense, home advantage, rho) using MLE.
        matches: list of dicts with keys 'home_team', 'away_team', 'home_goals', 'away_goals', 'is_neutral'
        weights: array of sample weights (e.g. exponential time decay weights)
        """
        if not matches:
            return

        all_teams = set()
        for m in matches:
            all_teams.add(m['home_team'])
            all_teams.add(m['away_team'])
        
        self.teams = sorted(list(all_teams))
        num_teams = len(self.teams)
        team_indices = {team: idx for idx, team in enumerate(self.teams)}

        if weights is None:
            weights = np.ones(len(matches))

        # Optimization variables: attack_params (N), defense_params (N), home_advantage (1), rho (1)
        # Total variables = 2*N + 2
        # Constraint: Average attack parameter = 1.0 (to prevent parameters from scaling infinitely)
        
        # Initial guess: attack=1.0, defense=-0.5, home=0.25, rho=0.0
        init_params = np.zeros(2 * num_teams + 2)
        init_params[:num_teams] = 1.0
        init_params[num_teams:2*num_teams] = -0.5
        init_params[2*num_teams] = 0.25
        init_params[2*num_teams+1] = 0.0

        def log_likelihood(params: np.ndarray) -> float:
            attacks = params[:num_teams]
            defenses = params[num_teams:2*num_teams]
            home_adv = params[2*num_teams]
            rho_val = params[2*num_teams+1]

            ll = 0.0
            for i, m in enumerate(matches):
                h_idx = team_indices[m['home_team']]
                a_idx = team_indices[m['away_team']]
                h_goals = m['home_goals']
                a_goals = m['away_goals']
                neutral = m.get('is_neutral', False)

                # Expectation
                h_adv_term = 0.0 if neutral else home_adv
                lambda_val = np.exp(attacks[h_idx] + defenses[a_idx] + h_adv_term)
                mu_val = np.exp(attacks[a_idx] + defenses[h_idx])

                # Dixon-Coles adjustment
                tau_val = self._tau(h_goals, a_goals, lambda_val, mu_val, rho_val)
                if tau_val <= 0:
                    return 1e10  # Penalize invalid parameter space
                
                match_ll = (
                    np.log(tau_val) +
                    h_goals * np.log(lambda_val) - lambda_val - np.log(float(math.factorial(h_goals))) +
                    a_goals * np.log(mu_val) - mu_val - np.log(float(math.factorial(a_goals)))
                )
                ll += weights[i] * match_ll

            return -ll  # Minimize negative log-likelihood

        # Constraint: Mean attack = 1.0
        def constraint_mean_attack(params):
            return np.mean(params[:num_teams]) - 1.0

        constraints = [{'type': 'eq', 'fun': constraint_mean_attack}]
        
        # Parameter bounds
        bounds = []
        for _ in range(num_teams):
            bounds.append((-3.0, 3.0))  # attack
        for _ in range(num_teams):
            bounds.append((-3.0, 3.0))  # defense
        bounds.append((-0.5, 1.5))      # home advantage
        bounds.append((-0.2, 0.2))      # rho

        res = minimize(log_likelihood, init_params, method='SLSQP', constraints=constraints, bounds=bounds)

        if res.success:
            fitted = res.x
            self.attack_parameters = {self.teams[i]: float(fitted[i]) for i in range(num_teams)}
            self.defense_parameters = {self.teams[i]: float(fitted[num_teams + i]) for i in range(num_teams)}
            self.home_advantage = float(fitted[2*num_teams])
            self.rho = float(fitted[2*num_teams+1])
        else:
            # Fallback to defaults on failure
            self.attack_parameters = {t: 1.0 for t in self.teams}
            self.defense_parameters = {t: -0.5 for t in self.teams}

    def predict_score_probabilities(self, home_team: str, away_team: str, 
                                   is_neutral: bool = False, max_goals: int = 8) -> np.ndarray:
        """
        Predicts scoreline probability matrix of size (max_goals+1, max_goals+1).
        cell (x, y) = P(home_goals = x, away_goals = y)
        """
        # If teams are unseen, use default parameters
        att_h = self.attack_parameters.get(home_team, 1.0)
        def_h = self.defense_parameters.get(home_team, -0.5)
        att_a = self.attack_parameters.get(away_team, 1.0)
        def_a = self.defense_parameters.get(away_team, -0.5)

        home_adv = 0.0 if is_neutral else self.home_advantage
        lambda_val = np.exp(att_h + def_a + home_adv)
        mu_val = np.exp(att_a + def_h)

        prob_matrix = np.zeros((max_goals + 1, max_goals + 1))
        for x in range(max_goals + 1):
            for y in range(max_goals + 1):
                p_h = poisson.pmf(x, lambda_val)
                p_a = poisson.pmf(y, mu_val)
                tau_val = self._tau(x, y, lambda_val, mu_val, self.rho)
                prob_matrix[x, y] = tau_val * p_h * p_a

        # Normalize matrix to ensure probabilities sum to 1.0
        prob_matrix /= np.sum(prob_matrix)
        return prob_matrix

    def predict_match_outcome(self, home_team: str, away_team: str, is_neutral: bool = False) -> Tuple[float, float, float]:
        """Returns probabilities (home_win, draw, away_win) by summing the score matrix."""
        prob_matrix = self.predict_score_probabilities(home_team, away_team, is_neutral)
        
        home_win = float(np.sum(np.triu(prob_matrix, 1).T))  # indices where home_goals > away_goals
        away_win = float(np.sum(np.tril(prob_matrix, -1).T))  # indices where away_goals > home_goals
        draw = float(np.sum(np.diag(prob_matrix)))            # indices where home_goals == away_goals
        
        return home_win, draw, away_win
