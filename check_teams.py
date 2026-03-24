import pandas as pd

hist = pd.read_csv('data/raw/all_matches_real.csv')
fix = pd.read_csv('data/raw/upcoming_fixtures.csv')

hist_teams = set(hist['home_team'].unique()) | set(hist['away_team'].unique())
fix_teams = set(fix['home_team'].unique()) | set(fix['away_team'].unique())

missing = fix_teams - hist_teams

print(f'Teams in fixtures NOT found in history ({len(missing)}):')
for t in sorted(missing):
    print(f'  {t}')
