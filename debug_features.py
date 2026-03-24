import pandas as pd
import sys
from pathlib import Path
from create_features_real import FeatureEngineer

# Load data
hist = pd.read_csv('data/raw/all_matches_real.csv')
hist['date'] = pd.to_datetime(hist['date'])
fix = pd.read_csv('data/raw/upcoming_fixtures.csv')
fix['date'] = pd.to_datetime(fix['date'])

print(f"Historical data: {len(hist)} matches")
print(f"Date range: {hist['date'].min().date()} to {hist['date'].max().date()}")
print(f"Fixtures: {len(fix)} matches")
print(f"\nHistorical league names: {sorted(hist['league'].unique())}")
print(f"\nFixture league names: {sorted(fix['league'].unique())}")

# Initialize feature engineer
engineer = FeatureEngineer(hist, n_matches=5, elo_k=32, load_elo=True)

# Test 3 specific teams
test_matches = fix.head(3)

for _, match in test_matches.iterrows():
    home = match['home_team']
    away = match['away_team']
    league = match['league']
    date = pd.Timestamp(match['date'])

    print(f"\n{'='*60}")
    print(f"Match: {home} vs {away}  ({league})")
    print(f"Date: {date.date()}")

    # Count history
    home_hist_count = len(hist[(hist['home_team'] == home) | (hist['away_team'] == home)])
    away_hist_count = len(hist[(hist['home_team'] == away) | (hist['away_team'] == away)])
    print(f"Home team history: {home_hist_count} matches")
    print(f"Away team history: {away_hist_count} matches")

    # Calculate form
    home_form = engineer.calculate_team_form_optimized(home, date)
    away_form = engineer.calculate_team_form_optimized(away, date)
    league_stats = engineer.calculate_league_stats_optimized(league, date)

    print(f"\nHome form:  draw_rate={home_form['draw_rate']:.3f}  "
          f"goals_scored={home_form['avg_goals_scored']:.2f}  "
          f"has_history={home_form['has_full_history']}")
    print(f"Away form:  draw_rate={away_form['draw_rate']:.3f}  "
          f"goals_scored={away_form['avg_goals_scored']:.2f}  "
          f"has_history={away_form['has_full_history']}")
    print(f"League:     draw_rate={league_stats['league_draw_rate']:.3f}  "
          f"recent={league_stats['league_recent_draw_rate']:.3f}")
    print(f"Home ELO:   {engineer.elo_ratings[home]:.0f}")
    print(f"Away ELO:   {engineer.elo_ratings[away]:.0f}")
