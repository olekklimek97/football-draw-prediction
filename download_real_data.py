"""
Real Football Data Downloader - 18 LEAGUES VERSION
Downloads historical data from football-data.co.uk
10 tier-1 + 5 tier-2 + 2 Scotland + 1 Czech, 3 seasons
"""
import pandas as pd
import requests
from pathlib import Path
from datetime import datetime
import time
import numpy as np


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
    18 LEAGUES: 10 tier-1 + 5 tier-2 + 2 Scotland + 1 Czech
    """
    
    print("\n" + "="*70)
    print("DOWNLOADING REAL FOOTBALL DATA - 18 LEAGUES")
    print("="*70)
    
    # Create directories
    raw_dir = Path('data/raw/historical')
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # TIER 1 ONLY - THE WORKING VERSION (10 leagues)
    leagues = {
        'E0': 'England_Premier',         # England
        'SP1': 'Spain_LaLiga',          # Spain
        'D1': 'Germany_Bundesliga',     # Germany
        'I1': 'Italy_SerieA',           # Italy
        'F1': 'France_Ligue1',          # France
        'N1': 'Netherlands_Eredivisie', # Netherlands
        'P1': 'Portugal_PrimeiraLiga',  # Portugal
        'T1': 'Turkey_SuperLig',        # Turkey
        'G1': 'Greece_SuperLeague',     # Greece
        'B1': 'Belgium_ProLeague',      # Belgium
    }    
    
    # 3 SEASONS including current
    seasons = [
        '2324',  # 2023-24
        '2425',  # 2024-25
        '2526'   # 2025-26 (current)
    ]
    
    base_url = "https://www.football-data.co.uk/mmz4281"
    
    downloaded = 0
    failed = 0
    
    print(f"\n📥 Target: {len(leagues)} leagues × {len(seasons)} seasons = {len(leagues) * len(seasons)} files")
    print()
    
    # Download each league/season combo
    for season in seasons:
        print(f"\n📅 Season {season[:2]}/{season[2:]}:")
        for code, name in leagues.items():
            url = f"{base_url}/{season}/{code}.csv"
            filename = f"{name}_{season}.csv"
            save_path = raw_dir / filename
            
            # Skip if already exists
            if save_path.exists():
                print(f"  ⊘ {name:30s} (already exists)")
                continue
            
            # Download
            print(f"  ↓ {name:30s} ", end='')
            if download_csv(url, save_path):
                downloaded += 1
            else:
                failed += 1
            
            # Be nice to the server
            time.sleep(0.3)
    
    print(f"\n" + "="*70)
    print(f"✓ Downloaded: {downloaded} new files")
    print(f"⊘ Skipped: {len(list(raw_dir.glob('*.csv'))) - downloaded} existing files")
    print(f"✗ Failed: {failed} files")
    if failed > 0:
        print(f"  Note: Some leagues may not have all seasons available")
    print(f"📁 Location: {raw_dir}")
    print("="*70)


def parse_football_data_csv(csv_path):
    """Parse football-data.co.uk CSV and extract relevant columns"""
    
    try:
        df = pd.read_csv(csv_path, encoding='latin1')
        
        # Key columns we need
        required_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']
        
        # Check if required columns exist
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            print(f"⚠️ Missing columns in {csv_path.name}: {missing}")
            return None
        
        # Parse date (try multiple formats)
        for date_format in ['%d/%m/%Y', '%d/%m/%y']:
            try:
                df['Date'] = pd.to_datetime(df['Date'], format=date_format, errors='coerce')
                if df['Date'].notna().any():
                    break
            except:
                continue
        
        # Drop rows with invalid dates
        df = df.dropna(subset=['Date'])
        
        if len(df) == 0:
            return None
        
        # Create is_draw
        df['is_draw'] = (df['FTR'] == 'D').astype(int)
        
        # Get draw odds (try multiple bookmakers)
        odds_cols = ['B365D', 'BWD', 'IWD', 'PSH', 'WHD', 'VCD', 'PSD', 'SJD', 'GBD', 'BbAvD']
        
        # Find first available odds column
        available_odds = [col for col in odds_cols if col in df.columns and df[col].notna().any()]
        
        if not available_odds:
            print(f"⚠️ No odds in {csv_path.name}")
            return None
        
        # Use first available bookmaker
        df['draw_odds'] = df[available_odds].bfill(axis=1).iloc[:, 0]
        
        # Extract what we need
        parsed = df[[
            'Date', 'HomeTeam', 'AwayTeam', 
            'FTHG', 'FTAG', 'FTR', 'is_draw', 'draw_odds'
        ]].copy()
        
        # Rename for consistency
        parsed.columns = [
            'date', 'home_team', 'away_team',
            'home_goals', 'away_goals', 'result', 'is_draw', 'draw_odds'
        ]
        
        # Add league info from filename
        league_name = csv_path.stem.rsplit('_', 1)[0]
        parsed['league'] = league_name.replace('_', ' ')
        
        # Clean NaN in critical columns
        parsed = parsed.dropna(subset=['date', 'draw_odds'])
        
        # Filter reasonable odds (2.0 to 6.0 for draws)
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
        print(f"Parsing: {csv_file.name:50s} ", end='')
        parsed = parse_football_data_csv(csv_file)
        
        if parsed is not None and len(parsed) > 0:
            all_data.append(parsed)
            print(f"✓ {len(parsed):4d} matches")
        else:
            print(f"✗ Failed")
    
    if not all_data:
        print("\n✗ No data could be parsed!")
        return None
    
    # Combine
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
        draw_rate = league_data['is_draw'].mean()
        avg_odds = league_data['draw_odds'].mean()
        date_range = f"{league_data['date'].min().strftime('%Y')}–{league_data['date'].max().strftime('%Y')}"
        print(f"    {league:30s} {len(league_data):4d} matches  {draw_rate:5.1%} draws  odds {avg_odds:.2f}  ({date_range})")
    
    # Save
    output_path = Path('data/raw/all_matches_real.csv')
    combined.to_csv(output_path, index=False)
    print(f"\n✓ Saved to: {output_path}")
    print("="*70)
    
    return combined


def main():
    """Main function"""
    
    print("\n" + "="*70)
    print("⚽ REAL FOOTBALL DATA - 18 LEAGUES")
    print("  10 Tier-1 + 5 Tier-2 + 2 Scotland + 1 Czech")
    print("="*70)
    
    # Step 1: Download
    download_historical_data()
    
    # Step 2: Parse & Combine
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


if __name__ == "__main__":
    main()