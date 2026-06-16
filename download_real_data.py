"""
Real Football Data Downloader - 7 SEASONS VERSION
Downloads historical data from football-data.co.uk
10 leagues, seasons 2019-20 through 2025-26

Completed seasons: cached forever (never re-downloaded)
Current season: re-downloaded if local file is older than 3 days
"""
import pandas as pd
import requests
from pathlib import Path
from datetime import datetime
import time
import numpy as np
import sys

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


# Ile dni trzymać plik bieżącego sezonu zanim odświeżymy
CURRENT_SEASON_MAX_AGE_DAYS = 3


def download_csv(url, save_path):
    """Download CSV file from URL"""
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        with open(save_path, 'wb') as f:
            f.write(response.content)

        print(f"✓ Downloaded: {save_path.name}")
        return True

    except Exception as e:
        print(f"✗ Failed: {save_path.name} - {e}")
        return False


def download_historical_data():
    """
    Download historical match data from football-data.co.uk
    10 leagues x 7 seasons = up to 70 files
    """

    print("\n" + "="*70)
    print("DOWNLOADING REAL FOOTBALL DATA - 7 SEASONS")
    print("="*70)

    raw_dir = Path('data/raw/historical')
    raw_dir.mkdir(parents=True, exist_ok=True)

    leagues = {
        'E0':  'England_Premier',
        'SP1': 'Spain_LaLiga',
        'D1':  'Germany_Bundesliga',
        'I1':  'Italy_SerieA',
        'F1':  'France_Ligue1',
        'N1':  'Netherlands_Eredivisie',
        'P1':  'Portugal_PrimeiraLiga',
        'T1':  'Turkey_SuperLig',
        'G1':  'Greece_SuperLeague',
        'B1':  'Belgium_ProLeague',
    }

    # 7 seasons — going back to 2019-20
    seasons = [
        '1920',  # 2019-20
        '2021',  # 2020-21
        '2122',  # 2021-22
        '2223',  # 2022-23
        '2324',  # 2023-24
        '2425',  # 2024-25
        '2526',  # 2025-26 (current)
    ]

    current_season = seasons[-1]
    base_url = "https://www.football-data.co.uk/mmz4281"

    downloaded = 0
    failed     = 0
    skipped    = 0
    refreshed  = 0

    print(f"\n📥 Target: {len(leagues)} leagues × {len(seasons)} seasons = {len(leagues) * len(seasons)} files")
    print(f"📅 Seasons: {seasons[0][:2]}/{seasons[0][2:]} → {seasons[-1][:2]}/{seasons[-1][2:]}")
    print(f"🔄 Current season ({current_season}): re-download if file older than {CURRENT_SEASON_MAX_AGE_DAYS} days")
    print()

    for season in seasons:
        print(f"\n📅 Season 20{season[:2]}/20{season[2:]}:")
        for code, name in leagues.items():
            url       = f"{base_url}/{season}/{code}.csv"
            filename  = f"{name}_{season}.csv"
            save_path = raw_dir / filename

            if save_path.exists():
                # Bieżący sezon — sprawdź wiek pliku
                if season == current_season:
                    file_age_days = (datetime.now() - datetime.fromtimestamp(save_path.stat().st_mtime)).days
                    if file_age_days >= CURRENT_SEASON_MAX_AGE_DAYS:
                        print(f"  🔄 {name:30s} (current season, {file_age_days}d old — refreshing)")
                        if download_csv(url, save_path):
                            refreshed += 1
                        else:
                            failed += 1
                        time.sleep(0.3)
                        continue
                    else:
                        print(f"  ⊘ {name:30s} (current season, {file_age_days}d old — fresh enough)")
                        skipped += 1
                        continue
                else:
                    # Zakończony sezon — nigdy nie pobieraj ponownie
                    print(f"  ⊘ {name:30s} (completed season)")
                    skipped += 1
                    continue

            print(f"  ↓ {name:30s} ", end='')
            if download_csv(url, save_path):
                downloaded += 1
            else:
                failed += 1

            time.sleep(0.3)

    print(f"\n" + "="*70)
    print(f"✓ Downloaded: {downloaded} new files")
    print(f"🔄 Refreshed: {refreshed} current season files")
    print(f"⊘ Skipped:    {skipped} existing files")
    print(f"✗ Failed:     {failed} files")
    if failed > 0:
        print(f"  Note: Some leagues may not have all seasons (normal)")
    print(f"📁 Location: {raw_dir}")
    print("="*70)


def parse_football_data_csv(csv_path):
    """
    Parse football-data.co.uk CSV and extract relevant columns.
    Also extracts draw odds AND home/away team previous match dates
    for rest day calculation.
    """

    try:
        df = pd.read_csv(csv_path, encoding='latin1')

        required_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            print(f"⚠️ Missing columns in {csv_path.name}: {missing}")
            return None

        # Parse date
        for date_format in ['%d/%m/%Y', '%d/%m/%y']:
            try:
                df['Date'] = pd.to_datetime(df['Date'], format=date_format, errors='coerce')
                if df['Date'].notna().any():
                    break
            except:
                continue

        df = df.dropna(subset=['Date'])

        if len(df) == 0:
            return None

        # Create is_draw and result
        df['is_draw'] = (df['FTR'] == 'D').astype(int)

        # Get draw odds - priority order
        odds_cols = ['AvgD', 'B365D', 'BWD', 'IWD', 'PSD', 'WHD', 'BbAvD']
        available_odds = [col for col in odds_cols if col in df.columns and df[col].notna().any()]

        if not available_odds:
            print(f"⚠️ No odds in {csv_path.name}")
            return None

        df['draw_odds'] = df[available_odds].bfill(axis=1).iloc[:, 0]

        # Extract columns
        parsed = df[[
            'Date', 'HomeTeam', 'AwayTeam',
            'FTHG', 'FTAG', 'FTR', 'is_draw', 'draw_odds'
        ]].copy()

        parsed.columns = [
            'date', 'home_team', 'away_team',
            'home_goals', 'away_goals', 'result', 'is_draw', 'draw_odds'
        ]

        # League name from filename
        league_name = csv_path.stem.rsplit('_', 1)[0]
        parsed['league'] = league_name.replace('_', ' ')

        # Clean up
        parsed = parsed.dropna(subset=['date', 'draw_odds'])
        parsed = parsed[(parsed['draw_odds'] >= 2.0) & (parsed['draw_odds'] <= 6.0)]

        return parsed

    except Exception as e:
        print(f"✗ Error parsing {csv_path.name}: {e}")
        return None


def combine_all_data():
    """Combine all downloaded CSVs into one master dataset"""

    print("\n" + "="*70)
    print("PARSING & COMBINING DATA")
    print("="*70)

    raw_dir = Path('data/raw/historical')

    if not raw_dir.exists():
        print("✗ No historical data found! Run download first.")
        return None

    csv_files = sorted(list(raw_dir.glob('*.csv')))

    if not csv_files:
        print("✗ No CSV files found!")
        return None

    print(f"\n📊 Found {len(csv_files)} CSV files")
    print()

    all_data = []

    for csv_file in csv_files:
        print(f"Parsing: {csv_file.name:55s} ", end='')
        parsed = parse_football_data_csv(csv_file)

        if parsed is not None and len(parsed) > 0:
            all_data.append(parsed)
            print(f"✓ {len(parsed):4d} matches")
        else:
            print(f"✗ Failed")

    if not all_data:
        print("\n✗ No data could be parsed!")
        return None

    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.sort_values('date').reset_index(drop=True)

    # Remove duplicates
    before_dedup = len(combined)
    combined = combined.drop_duplicates(
        subset=['date', 'home_team', 'away_team', 'league'],
        keep='first'
    )
    duplicates_removed = before_dedup - len(combined)

    print(f"\n" + "="*70)
    print(f"✓ Parsed {len(all_data)} files successfully")
    print(f"✓ Combined {len(combined):,} unique matches")
    if duplicates_removed > 0:
        print(f"✓ Removed {duplicates_removed} duplicates")

    print(f"\n📊 DATASET SUMMARY:")
    print(f"  📅 Date range: {combined['date'].min().date()} → {combined['date'].max().date()}")
    print(f"  ⚽ Total matches: {len(combined):,}")
    print(f"  🤝 Overall draw rate: {combined['is_draw'].mean():.1%}")
    print(f"  💰 Avg draw odds: {combined['draw_odds'].mean():.2f}")

    print(f"\n  🏆 BY LEAGUE:")
    for league in sorted(combined['league'].unique()):
        league_data = combined[combined['league'] == league]
        draw_rate   = league_data['is_draw'].mean()
        avg_odds    = league_data['draw_odds'].mean()
        date_range  = f"{league_data['date'].min().strftime('%Y')}–{league_data['date'].max().strftime('%Y')}"
        print(f"    {league:30s} {len(league_data):5d} matches  {draw_rate:5.1%} draws  "
              f"odds {avg_odds:.2f}  ({date_range})")

    output_path = Path('data/raw/all_matches_real.csv')
    combined.to_csv(output_path, index=False)
    print(f"\n✓ Saved to: {output_path}")
    print("="*70)

    return combined


def main():
    print("\n" + "="*70)
    print("⚽ REAL FOOTBALL DATA - 10 LEAGUES x 7 SEASONS")
    print("="*70)

    download_historical_data()
    combined = combine_all_data()

    if combined is not None:
        print("\n" + "="*70)
        print("✅ SUCCESS!")
        print("="*70)
        print(f"\n🎉 You now have {len(combined):,} REAL matches!")
        print(f"📊 From {combined['league'].nunique()} leagues")
        print(f"📅 Spanning {combined['date'].min().year} to {combined['date'].max().year}")
        print(f"\n💡 Next step: Create features")
        print(f"   Command: python create_features_real.py")
        print("="*70)
    else:
        print("\n✗ Failed to process data")

    input("\nPress ENTER to exit...")


if __name__ == "__main__":
    main()