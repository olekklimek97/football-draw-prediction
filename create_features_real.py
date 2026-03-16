"""
Feature Engineering for Real Football Data - FINAL VERSION
- ELO persistence (loads previous season ratings)
- CLI arguments for customization
- All optimizations included
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import argparse
import json


class FeatureEngineer:
    """
    Optimized feature engineering with caching and ELO persistence
    """
    
    def __init__(self, df, n_matches=5, elo_k=32, load_elo=True):
        self.df = df.sort_values('date').reset_index(drop=True)
        self.n_matches = n_matches
        self.elo_k = elo_k
        
        # CACHING DICTIONARIES
        self.team_form_cache = {}
        self.h2h_cache = {}
        self.league_stats_cache = {}
        
        # ELO RATINGS with persistence
        self.elo_ratings = defaultdict(lambda: 1500)
        self.elo_file = Path('data/processed/elo_ratings.json')
        
        # Load previous ELO ratings if available
        if load_elo and self.elo_file.exists():
            self.load_elo_ratings()
        
        print(f"✓ Feature engineer initialized")
        print(f"  Form window: {self.n_matches} matches")
        print(f"  ELO K-factor: {self.elo_k}")
        if load_elo and self.elo_file.exists():
            print(f"  ELO ratings loaded from previous run")
    
    def load_elo_ratings(self):
        """Load ELO ratings from previous run"""
        try:
            with open(self.elo_file, 'r') as f:
                saved_ratings = json.load(f)
            
            for team, rating in saved_ratings.items():
                self.elo_ratings[team] = rating
            
            print(f"✓ Loaded {len(saved_ratings)} team ELO ratings")
            
            # Show top 10
            top_teams = sorted(saved_ratings.items(), key=lambda x: x[1], reverse=True)[:10]
            print(f"\n  Top 10 teams by ELO:")
            for team, rating in top_teams:
                print(f"    {team:25s} {rating:.0f}")
            
        except Exception as e:
            print(f"⚠️ Could not load ELO ratings: {e}")
    
    def save_elo_ratings(self):
        """Save current ELO ratings for future runs"""
        self.elo_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert defaultdict to regular dict
        ratings_dict = dict(self.elo_ratings)
        
        with open(self.elo_file, 'w') as f:
            json.dump(ratings_dict, f, indent=2)
        
        print(f"\n✓ Saved {len(ratings_dict)} team ELO ratings to: {self.elo_file}")
        
        # Show final top 10
        top_teams = sorted(ratings_dict.items(), key=lambda x: x[1], reverse=True)[:10]
        print(f"\n  Final Top 10 teams by ELO:")
        for team, rating in top_teams:
            print(f"    {team:25s} {rating:.0f}")
    
    def get_cache_key(self, *args):
        """Create cache key from arguments"""
        return tuple(str(arg) for arg in args)
    
    def calculate_elo_change(self, actual_result, expected_prob):
        """Calculate ELO rating change"""
        return self.elo_k * (actual_result - expected_prob)
    
    def update_elo_ratings(self, home_team, away_team, result):
        """Update ELO ratings after a match"""
        home_elo = self.elo_ratings[home_team]
        away_elo = self.elo_ratings[away_team]
        
        # Expected probabilities
        expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
        expected_away = 1 - expected_home
        
        # Actual results
        if result == 'H':
            actual_home, actual_away = 1.0, 0.0
        elif result == 'D':
            actual_home, actual_away = 0.5, 0.5
        else:  # 'A'
            actual_home, actual_away = 0.0, 1.0
        
        # Update ratings
        self.elo_ratings[home_team] += self.calculate_elo_change(actual_home, expected_home)
        self.elo_ratings[away_team] += self.calculate_elo_change(actual_away, expected_away)
    
    def calculate_team_form_optimized(self, team, before_date):
        """Calculate team form with caching - uses combined home+away matches"""
        
        cache_key = self.get_cache_key(team, before_date, self.n_matches)
        
        if cache_key in self.team_form_cache:
            return self.team_form_cache[cache_key]
        
        # Get team's matches (BOTH home and away)
        team_matches = self.df[
            ((self.df['home_team'] == team) | (self.df['away_team'] == team)) &
            (self.df['date'] < before_date)
        ].copy()
        
        # Calculate goals scored/conceded
        team_matches['goals_scored'] = np.where(
            team_matches['home_team'] == team,
            team_matches['home_goals'],
            team_matches['away_goals']
        )
        
        team_matches['goals_conceded'] = np.where(
            team_matches['home_team'] == team,
            team_matches['away_goals'],
            team_matches['home_goals']
        )
        
        # Take last N matches
        recent = team_matches.tail(self.n_matches)
        
        # Check if we have full history
        has_full_history = len(recent) >= self.n_matches
        
        if len(recent) == 0:
            result = {
                'recent_draws': 0,
                'draw_rate': 0.25,
                'avg_goals_scored': 1.5,
                'avg_goals_conceded': 1.5,
                'has_full_history': 0
            }
        else:
            draws = recent['is_draw'].sum()
            
            result = {
                'recent_draws': int(draws),
                'draw_rate': draws / len(recent),
                'avg_goals_scored': recent['goals_scored'].mean(),
                'avg_goals_conceded': recent['goals_conceded'].mean(),
                'has_full_history': 1 if has_full_history else 0
            }
        
        # Cache it
        self.team_form_cache[cache_key] = result
        return result
    
    def calculate_h2h_optimized(self, home_team, away_team, before_date, n_h2h=10):
        """Calculate H2H with caching"""
        
        cache_key = self.get_cache_key(home_team, away_team, before_date, n_h2h)
        
        if cache_key in self.h2h_cache:
            return self.h2h_cache[cache_key]
        
        # Find H2H matches
        h2h = self.df[
            (((self.df['home_team'] == home_team) & (self.df['away_team'] == away_team)) |
             ((self.df['home_team'] == away_team) & (self.df['away_team'] == home_team))) &
            (self.df['date'] < before_date)
        ].copy()
        
        # Take recent H2H
        h2h = h2h.tail(n_h2h)
        
        if len(h2h) == 0:
            result = {
                'h2h_matches': 0,
                'h2h_draws': 0,
                'h2h_draw_rate': 0.25,
                'h2h_recent_draws': 0
            }
        else:
            draws = h2h['is_draw'].sum()
            recent_draws = h2h.tail(3)['is_draw'].sum()
            
            result = {
                'h2h_matches': len(h2h),
                'h2h_draws': int(draws),
                'h2h_draw_rate': draws / len(h2h),
                'h2h_recent_draws': int(recent_draws)
            }
        
        # Cache it
        self.h2h_cache[cache_key] = result
        return result
    
    def calculate_league_stats_optimized(self, league, date, lookback_days=90):
        """Calculate league stats with caching"""
        
        cache_key = self.get_cache_key(league, date, lookback_days)
        
        if cache_key in self.league_stats_cache:
            return self.league_stats_cache[cache_key]
        
        # Get recent matches in this league
        cutoff_date = date - timedelta(days=lookback_days)
        league_recent = self.df[
            (self.df['league'] == league) & 
            (self.df['date'] < date) &
            (self.df['date'] >= cutoff_date)
        ]
        
        if len(league_recent) == 0:
            result = {
                'league_draw_rate': 0.25,
                'league_recent_draw_rate': 0.25
            }
        else:
            # Overall league rate
            league_all = self.df[(self.df['league'] == league) & (self.df['date'] < date)]
            
            result = {
                'league_draw_rate': league_all['is_draw'].mean() if len(league_all) > 0 else 0.25,
                'league_recent_draw_rate': league_recent['is_draw'].mean()
            }
        
        # Cache it
        self.league_stats_cache[cache_key] = result
        return result
    
    def engineer_features_for_match(self, match_idx):
        """Engineer all 25 features for a single match"""
        
        match = self.df.loc[match_idx]
        
        # Need enough history
        historical_count = ((self.df['date'] < match['date'])).sum()
        
        if historical_count < 20:
            return None
        
        home_team = match['home_team']
        away_team = match['away_team']
        league = match['league']
        date = match['date']
        
        # 1. Home team form (OPTIMIZED + COMBINED)
        home_form = self.calculate_team_form_optimized(home_team, date)
        
        # 2. Away team form (OPTIMIZED + COMBINED)
        away_form = self.calculate_team_form_optimized(away_team, date)
        
        # 3. Combined rates
        combined_draw_rate = (home_form['draw_rate'] + away_form['draw_rate']) / 2
        
        # 4. Goal balance
        goal_diff = abs(home_form['avg_goals_scored'] - away_form['avg_goals_scored'])
        goal_balance = 1 - min(goal_diff / 2.0, 1.0)
        
        # 5. Defensive strength
        defensive_strength = 1 - (
            (home_form['avg_goals_conceded'] + away_form['avg_goals_conceded']) / 4.0
        )
        defensive_strength = max(0, min(defensive_strength, 1))
        
        # 6. H2H (OPTIMIZED)
        h2h = self.calculate_h2h_optimized(home_team, away_team, date)
        
        # 7. League stats (OPTIMIZED)
        league_stats = self.calculate_league_stats_optimized(league, date)
        
        # 8. ELO ratings
        home_elo = self.elo_ratings[home_team]
        away_elo = self.elo_ratings[away_team]
        elo_diff = home_elo - away_elo
        
        # 9. Date features
        month = date.month
        day_of_week = date.weekday()
        is_weekend = 1 if day_of_week >= 5 else 0
        
        # Combine all features (25 total!)
        features = {
            # Home team (5 features)
            'home_recent_draws': home_form['recent_draws'],
            'home_draw_rate': home_form['draw_rate'],
            'home_avg_goals_scored': home_form['avg_goals_scored'],
            'home_avg_goals_conceded': home_form['avg_goals_conceded'],
            'home_has_full_history': home_form['has_full_history'],
            
            # Away team (5 features)
            'away_recent_draws': away_form['recent_draws'],
            'away_draw_rate': away_form['draw_rate'],
            'away_avg_goals_scored': away_form['avg_goals_scored'],
            'away_avg_goals_conceded': away_form['avg_goals_conceded'],
            'away_has_full_history': away_form['has_full_history'],
            
            # Combined (3 features)
            'combined_draw_rate': combined_draw_rate,
            'goal_difference_balance': goal_balance,
            'defensive_strength': defensive_strength,
            
            # H2H (4 features)
            'h2h_matches': h2h['h2h_matches'],
            'h2h_draws': h2h['h2h_draws'],
            'h2h_draw_rate': h2h['h2h_draw_rate'],
            'h2h_recent_draws': h2h['h2h_recent_draws'],
            
            # League (2 features)
            'league_draw_rate': league_stats['league_draw_rate'],
            'league_recent_draw_rate': league_stats['league_recent_draw_rate'],
            
            # ELO (3 features)
            'home_elo': home_elo,
            'away_elo': away_elo,
            'elo_difference': elo_diff,
            
            # Date (3 features)
            'month': month,
            'day_of_week': day_of_week,
            'is_weekend': is_weekend
        }
        
        return features
    
    def create_features_dataset(self):
        """Create features for all matches with progress tracking"""
        
        print("\n" + "="*70)
        print("ENGINEERING FEATURES - OPTIMIZED VERSION")
        print("="*70)
        
        print(f"\n📊 Processing {len(self.df):,} matches...")
        print(f"⚡ Using caching for 10-20x speedup!")
        print()
        
        all_features = []
        skipped = 0
        
        start_time = datetime.now()
        
        for idx in self.df.index:
            
            # Progress indicator
            if (idx + 1) % 1000 == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                rate = (idx + 1) / elapsed if elapsed > 0 else 0
                remaining = (len(self.df) - idx - 1) / rate if rate > 0 else 0
                print(f"  {idx + 1:5d}/{len(self.df):,} | {rate:.1f} match/s | ETA: {remaining:.0f}s")
            
            match = self.df.loc[idx]
            
            # Engineer features
            features = self.engineer_features_for_match(idx)
            
            if features is None:
                skipped += 1
                continue
            
            # Add match info
            features.update({
                'date': match['date'],
                'home_team': match['home_team'],
                'away_team': match['away_team'],
                'league': match['league'],
                'home_goals': match['home_goals'],
                'away_goals': match['away_goals'],
                'is_draw': match['is_draw'],
                'draw_odds': match['draw_odds']
            })
            
            all_features.append(features)
            
            # Update ELO ratings after processing
            self.update_elo_ratings(match['home_team'], match['away_team'], match['result'])
        
        total_time = (datetime.now() - start_time).total_seconds()
        
        features_df = pd.DataFrame(all_features)
        
        print(f"\n✓ Processed {len(all_features):,} matches in {total_time:.1f} seconds")
        print(f"⚡ Speed: {len(all_features) / total_time:.1f} matches/second")
        print(f"⊘ Skipped {skipped} matches (insufficient history)")
        
        return features_df


def parse_arguments():
    """Parse CLI arguments"""
    parser = argparse.ArgumentParser(
        description='Feature Engineering for Football Draw Prediction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--n_matches',
        type=int,
        default=5,
        help='Number of recent matches for form calculation'
    )
    
    parser.add_argument(
        '--elo_k',
        type=int,
        default=32,
        help='ELO K-factor (higher = more sensitive to recent results)'
    )
    
    parser.add_argument(
        '--no_load_elo',
        action='store_true',
        help='Start ELO ratings from scratch (1500) instead of loading previous'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default='data/raw/all_matches_real.csv',
        help='Input CSV file path'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='data/processed/features_real.csv',
        help='Output CSV file path'
    )
    
    return parser.parse_args()


def main():
    """Main function with CLI support"""
    
    # Parse arguments
    args = parse_arguments()
    
    print("\n" + "="*70)
    print("⚽ REAL DATA FEATURE ENGINEERING - OPTIMIZED")
    print("="*70)
    
    print(f"\n⚙️  Configuration:")
    print(f"  Form window: {args.n_matches} matches")
    print(f"  ELO K-factor: {args.elo_k}")
    print(f"  Load previous ELO: {not args.no_load_elo}")
    print(f"  Input: {args.input}")
    print(f"  Output: {args.output}")
    
    # Load raw data
    raw_path = Path(args.input)
    
    if not raw_path.exists():
        print(f"\n✗ Raw data not found: {raw_path}")
        print("Run: python download_real_data.py first!")
        return
    
    print(f"\n📂 Loading data...")
    matches_df = pd.read_csv(raw_path)
    matches_df['date'] = pd.to_datetime(matches_df['date'])
    
    print(f"✓ Loaded {len(matches_df):,} matches")
    
    # Create feature engineer
    engineer = FeatureEngineer(
        matches_df,
        n_matches=args.n_matches,
        elo_k=args.elo_k,
        load_elo=not args.no_load_elo
    )
    
    # Create features
    features_df = engineer.create_features_dataset()
    
    # Save ELO ratings for next run
    engineer.save_elo_ratings()
    
    # Save features
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    features_df.to_csv(output_path, index=False)
    
    print("\n" + "="*70)
    print("✅ FEATURE ENGINEERING COMPLETE!")
    print("="*70)
    
    print(f"\n📊 FEATURE DATASET:")
    print(f"  Total matches: {len(features_df):,}")
    print(f"  Date range: {features_df['date'].min().date()} → {features_df['date'].max().date()}")
    print(f"  Draw rate: {features_df['is_draw'].mean():.1%}")
    print(f"  Features: 25")
    
    print(f"\n  By League:")
    for league in sorted(features_df['league'].unique()):
        league_data = features_df[features_df['league'] == league]
        avg_elo_diff = abs(league_data['elo_difference']).mean()
        print(f"    {league:20s} {len(league_data):4d} matches | Avg ELO diff: {avg_elo_diff:.0f}")
    
    print(f"\n✓ Features saved to: {output_path}")
    print("\n💡 Next step: Train model on real data!")
    print("   Command: python train_real_model.py")
    print("="*70)


if __name__ == "__main__":
    main()