"""
Enhanced Betting Agent V2 - WITH ALL IMPROVEMENTS
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from typing import Dict, List, Union


class EnhancedDrawBettingAgent:
    """
    Enhanced betting agent with production-ready improvements
    """
    
    # Constants (Fix #12 - Solution A)
    MAX_EXPECTED_SCORE = 0.5
    REQUIRED_FEATURES = [
        'combined_draw_rate',
        'goal_difference_balance',
        'home_draw_rate',
        'away_draw_rate'
    ]
    
    def __init__(
        self, 
        predictor,
        initial_bankroll=1000,
        kelly_fraction=0.25,
        max_single_bet_pct=0.02,
        max_weekly_exposure=0.10,
        min_confidence=0.35,
        min_ev=0.05,
        min_odds=2.8,
        max_odds=4.0
    ):
        # Validate predictor (Fix #6)
        if not hasattr(predictor, 'predict_draw_probability'):
            raise ValueError(
                "Predictor must have 'predict_draw_probability' method!"
            )
        
        self.predictor = predictor
        self.bankroll = initial_bankroll
        self.initial_bankroll = initial_bankroll
        self.kelly_fraction = kelly_fraction
        self.max_single_bet_pct = max_single_bet_pct
        self.max_weekly_exposure = max_weekly_exposure
        self.min_confidence = min_confidence
        self.min_ev = min_ev
        self.min_odds = min_odds
        self.max_odds = max_odds
        
        # Keep for future (Fix #7)
        self.bets = []
        self.results = []
        self.weekly_exposure = 0
        self.weekly_reset_date = datetime.now()
        self.peak_bankroll = initial_bankroll
        self.max_drawdown = 0
        
        print("✓ Agent initialized with strict validation")
    
    def validate_features(self, features: Dict) -> Dict:
        """
        Validate and clean input features (Fix #5)
        Returns validated features or raises error
        """
        if not isinstance(features, dict):
            raise ValueError("Features must be a dictionary!")
        
        # Check required features (Fix #13 - No defaults, fail fast!)
        missing = [f for f in self.REQUIRED_FEATURES if f not in features]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        
        # Validate value ranges
        for key, value in features.items():
            if isinstance(value, (int, float)):
                if np.isnan(value) or np.isinf(value):
                    raise ValueError(f"Invalid value for {key}: {value}")
        
        return features
    
    def reset_weekly_exposure(self):
        """Reset weekly counter if 7 days passed"""
        days_since = (datetime.now() - self.weekly_reset_date).days
        if days_since >= 7:
            self.weekly_exposure = 0
            self.weekly_reset_date = datetime.now()
    
    def record_bet(self, stake_pct: float):
        """
        Track bet in weekly exposure (Fix #2)
        Call this AFTER placing a bet
        """
        self.weekly_exposure += stake_pct
        print(f"✓ Weekly exposure now: {self.weekly_exposure*100:.2f}%")
    
    def calculate_vig_adjusted_ev(self, model_prob: float, odds: float) -> float:
        """Calculate EV adjusted for bookmaker margin"""
        try:
            raw_ev = (model_prob * odds) - 1
            vig_adjusted_ev = raw_ev / odds
            return vig_adjusted_ev
        except Exception as e:
            print(f"⚠️ EV calculation error: {e}")
            return 0.0
    
    def calculate_composite_score(
        self, 
        features: Dict, 
        model_prob: float, 
        odds: float
    ) -> tuple:
        """
        EV-focused composite score
        Returns: (score, breakdown_dict)
        """
        try:
            # EV component
            ev = self.calculate_vig_adjusted_ev(model_prob, odds)
            ev_score = min(max(ev / 0.3, 0), 1.0)
            
            # Confidence component
            confidence_score = (model_prob - 0.25) / 0.25
            confidence_score = min(max(confidence_score, 0), 1.0)
            
            # Odds quality
            ideal_odds = 3.25
            odds_deviation = abs(odds - ideal_odds) / ideal_odds
            odds_score = max(1.0 - odds_deviation, 0)
            
            # Consistency
            combined_draw_rate = features.get('combined_draw_rate', 0.25)
            consistency_score = min(combined_draw_rate / 0.35, 1.0)
            
            # Variance
            goal_diff = features.get('goal_difference_balance', 0.5)
            variance_score = max(1.0 - goal_diff, 0)
            
            # Weighted composite
            composite = (
                0.40 * ev_score +
                0.30 * confidence_score +
                0.15 * odds_score +
                0.10 * consistency_score +
                0.05 * variance_score
            )
            
            breakdown = {
                'ev_score': ev_score,
                'confidence_score': confidence_score,
                'odds_score': odds_score,
                'consistency_score': consistency_score,
                'variance_score': variance_score,
                'raw_ev': ev
            }
            
            return composite, breakdown
            
        except Exception as e:
            print(f"⚠️ Score calculation error: {e}")
            return 0.0, {}
    
    def calculate_fractional_kelly_stake(
        self, 
        model_prob: float, 
        odds: float, 
        composite_score: float
    ) -> float:
        """
        Two-stage Kelly stake calculation
        Uses CONSTANT max score (Fix #10, #12)
        """
        try:
            edge = model_prob - (1 / odds)
            
            if edge <= 0:
                return 0.0
            
            # Stage 1: Base Kelly
            kelly_pct = edge / (odds - 1)
            base_stake_pct = self.kelly_fraction * kelly_pct
            
            # Stage 2: Scale by quality (using constant!)
            score_normalized = composite_score / self.MAX_EXPECTED_SCORE
            scaled_stake_pct = base_stake_pct * score_normalized
            
            # Hard limit
            final_stake_pct = min(scaled_stake_pct, self.max_single_bet_pct)
            
            return final_stake_pct
            
        except Exception as e:
            print(f"⚠️ Stake calculation error: {e}")
            return 0.0
    
    def check_risk_limits(self, proposed_stake_pct: float) -> tuple:
        """Check if bet passes hard risk limits"""
        self.reset_weekly_exposure()
        
        # Bankroll minimum
        if self.bankroll < self.initial_bankroll * 0.50:
            return False, "Bankroll below 50% minimum"
        
        # Single bet limit
        if proposed_stake_pct > self.max_single_bet_pct:
            return False, f"Stake {proposed_stake_pct*100:.1f}% exceeds max {self.max_single_bet_pct*100}%"
        
        # Weekly exposure
        if self.weekly_exposure + proposed_stake_pct > self.max_weekly_exposure:
            return False, f"Weekly limit reached ({self.weekly_exposure*100:.1f}%)"
        
        return True, "OK"
    
    def evaluate_opportunity(
        self, 
        match_features: Union[Dict, pd.Series], 
        actual_odds: float, 
        match_info: Dict = None
    ) -> Dict:
        """
        Enhanced evaluation with all safety checks
        
        Args:
            match_features: Dict or Series with match data
            actual_odds: Current draw odds
            match_info: Optional match details
        
        Returns:
            Decision dictionary with bet recommendation
        """
        
        decision = {
            'bet': False,
            'stake_pct': 0,
            'stake_units': 0,
            'model_probability': 0,
            'implied_probability': 0,
            'edge': 0,
            'raw_ev': 0,
            'vig_adjusted_ev': 0,
            'composite_score': 0,
            'score_breakdown': {},
            'odds': actual_odds,
            'reasoning': []
        }
        
        try:
            # Convert Series to dict if needed
            if isinstance(match_features, pd.Series):
                match_features = match_features.to_dict()
            
            # Early odds check (Fix #9 - before heavy processing!)
            if actual_odds < self.min_odds:
                decision['reasoning'] = [f"Odds {actual_odds:.2f} below minimum {self.min_odds}"]
                return decision
            
            if actual_odds > self.max_odds:
                decision['reasoning'] = [f"Odds {actual_odds:.2f} above maximum {self.max_odds}"]
                return decision
            
            # Validate features (Fix #5)
            match_features = self.validate_features(match_features)
            
            # Get model prediction (Fix #4, #8 - error handling)
            try:
                model_prob = self.predictor.predict_draw_probability(match_features)[0]
            except Exception as e:
                decision['reasoning'] = [f"Model prediction failed: {str(e)}"]
                return decision
            
            # Calculate metrics
            composite_score, score_breakdown = self.calculate_composite_score(
                match_features,
                model_prob,
                actual_odds
            )
            
            raw_ev = (model_prob * actual_odds) - 1
            vig_adjusted_ev = self.calculate_vig_adjusted_ev(model_prob, actual_odds)
            implied_prob = 1 / actual_odds
            edge = model_prob - implied_prob
            
            # Update decision with calculated values
            decision.update({
                'model_probability': model_prob,
                'implied_probability': implied_prob,
                'edge': edge,
                'raw_ev': raw_ev,
                'vig_adjusted_ev': vig_adjusted_ev,
                'composite_score': composite_score,
                'score_breakdown': score_breakdown
            })
            
            # Check filters
            reasons = []
            
            if model_prob < self.min_confidence:
                reasons.append(f"Confidence {model_prob:.3f} below minimum {self.min_confidence}")
                decision['reasoning'] = reasons
                return decision
            
            if vig_adjusted_ev < self.min_ev:
                reasons.append(f"EV {vig_adjusted_ev:.3f} below minimum {self.min_ev}")
                decision['reasoning'] = reasons
                return decision
            
            if edge <= 0:
                reasons.append(f"No edge: {edge:.3f}")
                decision['reasoning'] = reasons
                return decision
            
            # Calculate stake
            stake_pct = self.calculate_fractional_kelly_stake(
                model_prob, 
                actual_odds, 
                composite_score
            )
            
            # Check risk limits
            risk_ok, risk_msg = self.check_risk_limits(stake_pct)
            if not risk_ok:
                reasons.append(f"Risk limit: {risk_msg}")
                decision['reasoning'] = reasons
                return decision
            
            # All checks passed!
            stake_units = self.bankroll * stake_pct
            
            decision['bet'] = True
            decision['stake_pct'] = stake_pct
            decision['stake_units'] = stake_units
            decision['reasoning'] = [
                f"✓ Confidence: {model_prob:.3f}",
                f"✓ Score: {composite_score:.3f}",
                f"✓ EV: {vig_adjusted_ev:.3f}",
                f"✓ Edge: {edge:.3f}",
                f"✓ Stake: {stake_pct*100:.2f}%"
            ]
            
            return decision
            
        except ValueError as e:
            # Validation errors
            decision['reasoning'] = [f"Validation error: {str(e)}"]
            return decision
            
        except Exception as e:
            # Unexpected errors
            decision['reasoning'] = [f"Unexpected error: {str(e)}"]
            print(f"❌ Error in evaluate_opportunity: {e}")
            return decision
    
    def evaluate_opportunities_batch(
        self, 
        matches_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Batch evaluation for multiple matches (Fix #11 - Optimization)
        
        Args:
            matches_df: DataFrame with columns for features and odds
        
        Returns:
            DataFrame with decisions for all matches
        """
        print(f"🔍 Batch evaluating {len(matches_df)} matches...")
        
        results = []
        
        for idx, match in matches_df.iterrows():
            try:
                decision = self.evaluate_opportunity(
                    match,
                    match.get('draw_odds', 3.0),
                    match_info={
                        'home_team': match.get('home_team', 'Unknown'),
                        'away_team': match.get('away_team', 'Unknown'),
                        'league': match.get('league', 'Unknown')
                    }
                )
                
                results.append({
                    'match_id': idx,
                    'home_team': match.get('home_team'),
                    'away_team': match.get('away_team'),
                    'league': match.get('league'),
                    'odds': decision['odds'],
                    'model_prob': decision['model_probability'],
                    'edge': decision['edge'],
                    'composite_score': decision['composite_score'],
                    'bet': decision['bet'],
                    'stake_units': decision['stake_units']
                })
                
            except Exception as e:
                print(f"⚠️ Error evaluating match {idx}: {e}")
                continue
        
        results_df = pd.DataFrame(results)
        print(f"✓ Evaluated {len(results_df)} matches successfully")
        
        return results_df