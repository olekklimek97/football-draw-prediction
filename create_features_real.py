"""
Feature Engineering for Real Football Data - v2

Generates 29 features per match:
  - 28 model features (used by DrawPredictor)
  - 1 extra: odds_implied_draw_prob (used in confidence score only,
    deliberately excluded from the model to avoid market bias)

New in v2:
  - odds_implied_draw_prob  (market wisdom — for confidence scoring)
  - home_rest_days          (days since home team's last match)
  - away_rest_days          (days since away team's last match)
  - season_progress         (how far through the season we are)
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import argparse
import json
import sys

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


class FeatureEngineer:
    """
    Feature engineering with caching and ELO persistence.
    v2: adds odds-implied probability, rest days, season stage.

    Produces 29 feature columns. The model uses 28 of them;
    odds_implied_draw_prob is stored for confidence scoring only.
    """

    def __init__(self, df, n_matches=5, elo_k=32, load_elo=False):
        self.df       = df.sort_values('date').reset_index(drop=True)
        self.n_matches = n_matches
        self.elo_k    = elo_k

        # Caching
        self.team_form_cache   = {}
        self.h2h_cache         = {}
        self.league_stats_cache = {}
        self.rest_days_cache   = {}
        self.season_cache      = {}

        # ELO
        self.elo_ratings = defaultdict(lambda: 1500)
        self.elo_file    = Path('data/processed/elo_ratings.json')

        self._elo_loaded = False
        if load_elo and self.elo_file.exists():
            self.load_elo_ratings()
            self._elo_loaded = True

        print(f"✓ Feature engineer initialized")
        print(f"  Form window: {self.n_matches} matches")
        print(f"  ELO K-factor: {self.elo_k}")
        if self._elo_loaded:
            print(f"  ELO: loaded from file (prediction mode)")
        else:
            print(f"  ELO: starting fresh from 1500 (training mode — avoids double-counting)")

    def load_elo_ratings(self):
        try:
            with open(self.elo_file, 'r') as f:
                saved_ratings = json.load(f)
            for team, rating in saved_ratings.items():
                self.elo_ratings[team] = rating
            print(f"✓ Loaded {len(saved_ratings)} team ELO ratings")
            top_teams = sorted(saved_ratings.items(), key=lambda x: x[1], reverse=True)[:10]
            print(f"\n  Top 10 teams by ELO:")
            for team, rating in top_teams:
                print(f"    {team:25s} {rating:.0f}")
        except Exception as e:
            print(f"⚠️ Could not load ELO ratings: {e}")

    def save_elo_ratings(self):
        self.elo_file.parent.mkdir(parents=True, exist_ok=True)
        ratings_dict = dict(self.elo_ratings)
        with open(self.elo_file, 'w') as f:
            json.dump(ratings_dict, f, indent=2)
        print(f"\n✓ Saved {len(ratings_dict)} team ELO ratings to: {self.elo_file}")
        top_teams = sorted(ratings_dict.items(), key=lambda x: x[1], reverse=True)[:10]
        print(f"\n  Final Top 10 teams by ELO:")
        for team, rating in top_teams:
            print(f"    {team:25s} {rating:.0f}")

    def get_cache_key(self, *args):
        return tuple(str(arg) for arg in args)

    def calculate_elo_change(self, actual_result, expected_prob):
        return self.elo_k * (actual_result - expected_prob)

    def update_elo_ratings(self, home_team, away_team, result):
        home_elo = self.elo_ratings[home_team]
        away_elo = self.elo_ratings[away_team]

        expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
        expected_away = 1 - expected_home

        if result == 'H':
            actual_home, actual_away = 1.0, 0.0
        elif result == 'D':
            actual_home, actual_away = 0.5, 0.5
        else:
            actual_home, actual_away = 0.0, 1.0

        self.elo_ratings[home_team] += self.calculate_elo_change(actual_home, expected_home)
        self.elo_ratings[away_team] += self.calculate_elo_change(actual_away, expected_away)

    def calculate_team_form_optimized(self, team, before_date):
        cache_key = self.get_cache_key(team, before_date, self.n_matches)
        if cache_key in self.team_form_cache:
            return self.team_form_cache[cache_key]

        team_matches = self.df[
            ((self.df['home_team'] == team) | (self.df['away_team'] == team)) &
            (self.df['date'] < before_date)
        ].copy()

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

        recent          = team_matches.tail(self.n_matches)
        has_full_history = len(recent) >= self.n_matches

        if len(recent) == 0:
            result = {
                'recent_draws':       0,
                'draw_rate':          0.25,
                'avg_goals_scored':   1.5,
                'avg_goals_conceded': 1.5,
                'has_full_history':   0
            }
        else:
            draws  = recent['is_draw'].sum()
            result = {
                'recent_draws':       int(draws),
                'draw_rate':          draws / len(recent),
                'avg_goals_scored':   recent['goals_scored'].mean(),
                'avg_goals_conceded': recent['goals_conceded'].mean(),
                'has_full_history':   1 if has_full_history else 0
            }

        self.team_form_cache[cache_key] = result
        return result

    def calculate_h2h_optimized(self, home_team, away_team, before_date, n_h2h=10):
        cache_key = self.get_cache_key(home_team, away_team, before_date, n_h2h)
        if cache_key in self.h2h_cache:
            return self.h2h_cache[cache_key]

        h2h = self.df[
            (((self.df['home_team'] == home_team) & (self.df['away_team'] == away_team)) |
             ((self.df['home_team'] == away_team) & (self.df['away_team'] == home_team))) &
            (self.df['date'] < before_date)
        ].tail(n_h2h)

        if len(h2h) == 0:
            result = {
                'h2h_matches':      0,
                'h2h_draws':        0,
                'h2h_draw_rate':    0.25,
                'h2h_recent_draws': 0
            }
        else:
            draws        = h2h['is_draw'].sum()
            recent_draws = h2h.tail(3)['is_draw'].sum()
            result = {
                'h2h_matches':      len(h2h),
                'h2h_draws':        int(draws),
                'h2h_draw_rate':    draws / len(h2h),
                'h2h_recent_draws': int(recent_draws)
            }

        self.h2h_cache[cache_key] = result
        return result

    def calculate_league_stats_optimized(self, league, date, lookback_days=90):
        cache_key = self.get_cache_key(league, date, lookback_days)
        if cache_key in self.league_stats_cache:
            return self.league_stats_cache[cache_key]

        cutoff_date  = date - timedelta(days=lookback_days)
        league_recent = self.df[
            (self.df['league'] == league) &
            (self.df['date'] < date) &
            (self.df['date'] >= cutoff_date)
        ]

        if len(league_recent) == 0:
            result = {
                'league_draw_rate':        0.25,
                'league_recent_draw_rate': 0.25
            }
        else:
            league_all = self.df[(self.df['league'] == league) & (self.df['date'] < date)]
            result = {
                'league_draw_rate':        league_all['is_draw'].mean() if len(league_all) > 0 else 0.25,
                'league_recent_draw_rate': league_recent['is_draw'].mean()
            }

        self.league_stats_cache[cache_key] = result
        return result

    # ── Rest days ────────────────────────────────────────────────────────────
    def calculate_rest_days(self, team, before_date):
        """
        Days since team's last match before this date.
        Short rest (< 4 days) correlates with more draws due to fatigue.
        Typical week = 7 days. Returns 7 as default if no history.
        Capped at 14 days — anything longer (international breaks, etc.)
        has no meaningful tactical effect and would distort predictions.
        Previous cap of 21 caused ALL matches after international breaks
        to get inflated draw probabilities (matchday 1 bug).
        """
        cache_key = self.get_cache_key('rest', team, before_date)
        if cache_key in self.rest_days_cache:
            return self.rest_days_cache[cache_key]

        team_matches = self.df[
            ((self.df['home_team'] == team) | (self.df['away_team'] == team)) &
            (self.df['date'] < before_date)
        ]

        if len(team_matches) == 0:
            result = 7  # Default: assume normal rest
        else:
            last_match_date = team_matches['date'].max()
            days = (before_date - last_match_date).days
            result = min(days, 14)  # Cap at 14 (international breaks = 14)

        self.rest_days_cache[cache_key] = result
        return result

    # ── Season progress ─────────────────────────────────────────────────────
    def calculate_season_progress(self, league, date):
        """
        How far through the current season we are (0.0 = start, 1.0 = end).
        Football seasons run roughly August to May (10 months).
        Calendar-based: Aug=0.0, May=1.0. June/July = pre-season = 0.0.
        """
        cache_key = self.get_cache_key('season', league, date)
        if cache_key in self.season_cache:
            return self.season_cache[cache_key]

        month = date.month
        season_months = [8, 9, 10, 11, 12, 1, 2, 3, 4, 5]

        if month in season_months:
            pos    = season_months.index(month)
            result = pos / (len(season_months) - 1)
        else:
            result = 0.0  # June/July = pre-season

        self.season_cache[cache_key] = result
        return result

    # ── Odds-implied probability ─────────────────────────────────────────────
    @staticmethod
    def calculate_odds_implied_prob(draw_odds):
        """
        Convert raw draw odds to implied probability.
        Removes bookmaker margin using simple normalization.
        Falls back to 0.25 if odds missing.

        Note: this feature is generated for the dataset but is NOT used
        by the model — it's used only in the confidence score at prediction
        time. See DrawPredictor.ALLOWED_FEATURES for the model's 28 features.
        """
        if pd.isna(draw_odds) or draw_odds <= 0:
            return 0.25
        return 1.0 / draw_odds

    def engineer_features_for_match(self, match_idx):
        """
        Engineer all features for a single match.
        Returns 29 feature columns (28 for model + odds_implied_draw_prob).
        """

        match = self.df.loc[match_idx]

        historical_count = (self.df['date'] < match['date']).sum()
        if historical_count < 20:
            return None

        home_team = match['home_team']
        away_team = match['away_team']
        league    = match['league']
        date      = match['date']

        # Existing features
        home_form    = self.calculate_team_form_optimized(home_team, date)
        away_form    = self.calculate_team_form_optimized(away_team, date)
        combined_draw_rate  = (home_form['draw_rate'] + away_form['draw_rate']) / 2
        goal_diff           = abs(home_form['avg_goals_scored'] - away_form['avg_goals_scored'])
        goal_balance        = 1 - min(goal_diff / 2.0, 1.0)
        defensive_strength  = 1 - ((home_form['avg_goals_conceded'] + away_form['avg_goals_conceded']) / 4.0)
        defensive_strength  = max(0, min(defensive_strength, 1))
        h2h          = self.calculate_h2h_optimized(home_team, away_team, date)
        league_stats = self.calculate_league_stats_optimized(league, date)
        home_elo     = self.elo_ratings[home_team]
        away_elo     = self.elo_ratings[away_team]
        elo_diff     = home_elo - away_elo
        month        = date.month
        day_of_week  = date.weekday()
        is_weekend   = 1 if day_of_week >= 5 else 0

        # Rest days
        home_rest_days = self.calculate_rest_days(home_team, date)
        away_rest_days = self.calculate_rest_days(away_team, date)

        # Season progress
        season_progress = self.calculate_season_progress(league, date)

        # Odds-implied probability (stored but not used by model)
        draw_odds = match.get('draw_odds', np.nan)
        odds_implied_draw_prob = self.calculate_odds_implied_prob(draw_odds)

        features = {
            # Home team (5)
            'home_recent_draws':       home_form['recent_draws'],
            'home_draw_rate':          home_form['draw_rate'],
            'home_avg_goals_scored':   home_form['avg_goals_scored'],
            'home_avg_goals_conceded': home_form['avg_goals_conceded'],
            'home_has_full_history':   home_form['has_full_history'],

            # Away team (5)
            'away_recent_draws':       away_form['recent_draws'],
            'away_draw_rate':          away_form['draw_rate'],
            'away_avg_goals_scored':   away_form['avg_goals_scored'],
            'away_avg_goals_conceded': away_form['avg_goals_conceded'],
            'away_has_full_history':   away_form['has_full_history'],

            # Combined (3)
            'combined_draw_rate':      combined_draw_rate,
            'goal_difference_balance': goal_balance,
            'defensive_strength':      defensive_strength,

            # H2H (4)
            'h2h_matches':      h2h['h2h_matches'],
            'h2h_draws':        h2h['h2h_draws'],
            'h2h_draw_rate':    h2h['h2h_draw_rate'],
            'h2h_recent_draws': h2h['h2h_recent_draws'],

            # League (2)
            'league_draw_rate':        league_stats['league_draw_rate'],
            'league_recent_draw_rate': league_stats['league_recent_draw_rate'],

            # ELO (3)
            'home_elo':       home_elo,
            'away_elo':       away_elo,
            'elo_difference': elo_diff,

            # Date (3)
            'month':       month,
            'day_of_week': day_of_week,
            'is_weekend':  is_weekend,

            # New features (4) — 3 for model + 1 for confidence scoring only
            'home_rest_days':          home_rest_days,
            'away_rest_days':          away_rest_days,
            'season_progress':         season_progress,
            'odds_implied_draw_prob':  odds_implied_draw_prob,
        }

        return features

    def create_features_dataset(self):
        """Create features for all matches with progress tracking"""

        print("\n" + "="*70)
        print("ENGINEERING FEATURES - v2")
        print("  29 columns total: 28 model features + odds_implied_draw_prob")
        print("="*70)
        print(f"\n  New features: home_rest_days, away_rest_days, "
              f"season_progress, odds_implied_draw_prob")
        print(f"\n📊 Processing {len(self.df):,} matches...")
        print(f"⚡ Using caching for speedup")
        print()

        all_features = []
        skipped      = 0
        start_time   = datetime.now()

        for idx in self.df.index:
            if (idx + 1) % 1000 == 0:
                elapsed   = (datetime.now() - start_time).total_seconds()
                rate      = (idx + 1) / elapsed if elapsed > 0 else 0
                remaining = (len(self.df) - idx - 1) / rate if rate > 0 else 0
                print(f"  {idx + 1:5d}/{len(self.df):,} | {rate:.1f} match/s | ETA: {remaining:.0f}s")

            match    = self.df.loc[idx]
            features = self.engineer_features_for_match(idx)

            if features is None:
                skipped += 1
                continue

            features.update({
                'date':       match['date'],
                'home_team':  match['home_team'],
                'away_team':  match['away_team'],
                'league':     match['league'],
                'home_goals': match['home_goals'],
                'away_goals': match['away_goals'],
                'is_draw':    match['is_draw'],
                'draw_odds':  match['draw_odds']
            })

            all_features.append(features)

            # Update ELO after processing
            self.update_elo_ratings(match['home_team'], match['away_team'], match['result'])

        total_time  = (datetime.now() - start_time).total_seconds()
        features_df = pd.DataFrame(all_features)

        print(f"\n✓ Processed {len(all_features):,} matches in {total_time:.1f}s")
        print(f"⚡ Speed: {len(all_features) / total_time:.1f} matches/second")
        print(f"⊘ Skipped {skipped} matches (insufficient history)")

        return features_df


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Feature Engineering v2 - 29 columns (28 model + 1 confidence)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--n_matches',   type=int,  default=5)
    parser.add_argument('--elo_k',       type=int,  default=32)
    parser.add_argument('--no_load_elo', action='store_true')
    parser.add_argument('--input',       type=str,  default='data/raw/all_matches_real.csv')
    parser.add_argument('--output',      type=str,  default='data/processed/features_real.csv')
    return parser.parse_args()


def main():
    args = parse_arguments()

    print("\n" + "="*70)
    print("⚽ FEATURE ENGINEERING v2")
    print("  29 columns: 28 model features + odds_implied_draw_prob")
    print("="*70)
    print(f"\n⚙️  Config:")
    print(f"  Form window:       {args.n_matches} matches")
    print(f"  ELO K-factor:      {args.elo_k}")
    print(f"  Load previous ELO: {not args.no_load_elo}")
    print(f"  Input:             {args.input}")
    print(f"  Output:            {args.output}")

    raw_path = Path(args.input)
    if not raw_path.exists():
        print(f"\n✗ Raw data not found: {raw_path}")
        print("Run: python download_real_data.py first!")
        return

    print(f"\n📂 Loading data...")
    matches_df         = pd.read_csv(raw_path)
    matches_df['date'] = pd.to_datetime(matches_df['date'])
    print(f"✓ Loaded {len(matches_df):,} matches")

    engineer = FeatureEngineer(
        matches_df,
        n_matches=args.n_matches,
        elo_k=args.elo_k,
        load_elo=False  # Always start fresh for training — avoids ELO double-counting
    )

    features_df = engineer.create_features_dataset()
    engineer.save_elo_ratings()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(output_path, index=False)

    # Count model features vs total columns
    meta_cols     = {'date', 'home_team', 'away_team', 'league', 'home_goals', 'away_goals', 'is_draw', 'draw_odds'}
    feature_cols  = [c for c in features_df.columns if c not in meta_cols]

    print("\n" + "="*70)
    print("✅ FEATURE ENGINEERING COMPLETE!")
    print("="*70)
    print(f"\n📊 DATASET:")
    print(f"  Total matches:    {len(features_df):,}")
    print(f"  Date range:       {features_df['date'].min().date()} → {features_df['date'].max().date()}")
    print(f"  Draw rate:        {features_df['is_draw'].mean():.1%}")
    print(f"  Feature columns:  {len(feature_cols)} (28 model + 1 confidence-only)")

    print(f"\n  New feature stats:")
    print(f"  home_rest_days:         avg {features_df['home_rest_days'].mean():.1f} days")
    print(f"  away_rest_days:         avg {features_df['away_rest_days'].mean():.1f} days")
    print(f"  season_progress:        avg {features_df['season_progress'].mean():.2f}")
    print(f"  odds_implied_draw_prob: avg {features_df['odds_implied_draw_prob'].mean():.3f}")

    print(f"\n✓ Features saved to: {output_path}")
    print(f"\n💡 Next step: python train_real_model.py")
    print("="*70)


if __name__ == "__main__":
    main()