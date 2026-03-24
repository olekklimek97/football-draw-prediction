"""
Fetch upcoming fixtures from football-data.co.uk
FREE, has ODDS, all 10 leagues - WITH PROPER FILTERING & CACHING

Set TEST_MODE = True  to grab recent PAST fixtures for pipeline testing
Set TEST_MODE = False for real upcoming fixtures (normal use)
"""
import pandas as pd
from pathlib import Path
from datetime import datetime
import os


# ====================== CONFIG ======================
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
CACHE_FILE = Path('data/cache/fixtures_cache.csv')
CACHE_TIMESTAMP_FILE = Path('data/cache/fixtures_timestamp.txt')
CACHE_MAX_AGE_HOURS = 1
DAYS_AHEAD = 14       # For real mode: fixtures in next N days
DAYS_BACK = 7         # For test mode: fixtures in past N days
TEST_MODE = True      # <- flip to False when international break ends
# ====================================================


LEAGUE_MAP = {
    'E0': 'Premier League',
    'SP1': 'La Liga',
    'D1': 'Bundesliga',
    'I1': 'Serie A',
    'F1': 'Ligue 1',
    'N1': 'Eredivisie',
    'P1': 'Primeira Liga',
    'T1': 'Super Lig',
    'G1': 'Super League',
    'B1': 'Pro League'
}


def is_cache_valid():
    if not CACHE_FILE.exists() or not CACHE_TIMESTAMP_FILE.exists():
        return False
    try:
        with open(CACHE_TIMESTAMP_FILE, 'r') as f:
            cache_time = datetime.fromisoformat(f.read().strip())
        age_hours = (datetime.now() - cache_time).total_seconds() / 3600
        if age_hours < CACHE_MAX_AGE_HOURS:
            print(f"✅ Using cached data (age: {age_hours:.1f} hours)")
            return True
        else:
            print(f"⚠️  Cache expired ({age_hours:.1f} hours old)")
            return False
    except Exception as e:
        print(f"⚠️  Cache check failed: {e}")
        return False


def save_cache(df):
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CACHE_FILE, index=False)
        with open(CACHE_TIMESTAMP_FILE, 'w') as f:
            f.write(datetime.now().isoformat())
        print(f"💾 Cached for future use")
    except Exception as e:
        print(f"⚠️  Cache save failed: {e}")


def parse_date_flexible(date_str):
    if pd.isna(date_str):
        return None
    formats = ['%d/%m/%Y', '%d/%m/%y', '%d-%m-%Y', '%Y-%m-%d']
    for fmt in formats:
        try:
            return pd.to_datetime(date_str, format=fmt)
        except:
            continue
    try:
        return pd.to_datetime(date_str)
    except:
        return None


def download_fixtures():
    print("⬇️  Downloading from football-data.co.uk...")
    try:
        df = pd.read_csv(FIXTURES_URL)
        print(f"✅ Downloaded {len(df)} total rows")
        save_cache(df)
        return df
    except Exception as e:
        print(f"❌ Download failed: {e}")
        if CACHE_FILE.exists():
            print("⚠️  Using expired cache as fallback...")
            return pd.read_csv(CACHE_FILE)
        return None


def fetch_upcoming_fixtures(days_ahead=DAYS_AHEAD, days_back=DAYS_BACK,
                             test_mode=TEST_MODE, use_cache=True):
    """
    Fetch fixtures from football-data.co.uk

    Args:
        days_ahead : look forward this many days (normal mode)
        days_back  : look backward this many days (test mode)
        test_mode  : if True, fetch recent PAST fixtures for testing
        use_cache  : use cached CSV if still fresh

    Returns:
        DataFrame with matches + odds, or None
    """

    print("\n" + "="*70)
    if test_mode:
        print("📥 FETCHING FIXTURES - TEST MODE (recent past matches)")
    else:
        print("📥 FETCHING UPCOMING FIXTURES FROM FOOTBALL-DATA.CO.UK")
    print("="*70)
    print(f"🌐 Source: {FIXTURES_URL}")
    print()

    # Load from cache or download
    if use_cache and is_cache_valid():
        df = pd.read_csv(CACHE_FILE)
    else:
        df = download_fixtures()
        if df is None:
            return None

    # Filter to our 10 leagues
    df = df[df['Div'].isin(LEAGUE_MAP.keys())].copy()
    print(f"📊 Found {len(df)} fixtures across our 10 leagues")

    if len(df) == 0:
        print("❌ No fixtures found for our leagues!")
        return None

    df['league'] = df['Div'].map(LEAGUE_MAP)

    # Parse dates
    df['date'] = df['Date'].apply(parse_date_flexible)
    df = df[df['date'].notna()].copy()

    now = pd.Timestamp.now()

    # Date window: past or future
    if test_mode:
        start = now - pd.Timedelta(days=days_back)
        end   = now
        print(f"📅 TEST MODE: Looking at {start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}")
    else:
        start = now
        end   = now + pd.Timedelta(days=days_ahead)
        print(f"📅 LIVE MODE: Looking at {start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}")

    df = df[(df['date'] >= start) & (df['date'] <= end)].copy()
    print(f"✅ Matched {len(df)} fixtures in window")

    if len(df) == 0:
        print("⚠️  No fixtures found in this window.")
        if not test_mode:
            print("   Site may not have posted next round yet (international break?)")
            print("   Try again in a few days, or set TEST_MODE = True")
        return None

    # Pick best available draw odds column
    # Prefer AvgD (market average) then fall back through bookmakers
    odds_candidates = ['AvgD', 'B365D', 'PSD', 'BVD', 'BWD', 'BbAvD']
    chosen_odds_col = None
    for col in odds_candidates:
        if col in df.columns and df[col].notna().any():
            chosen_odds_col = col
            print(f"💰 Using odds column: {chosen_odds_col}")
            break

    if chosen_odds_col is None:
        print("⚠️  No odds column found - proceeding without odds")
        df['draw_odds'] = None
    else:
        df['draw_odds'] = df[chosen_odds_col]

    # Rename to standard format
    df = df.rename(columns={
        'HomeTeam': 'home_team',
        'AwayTeam': 'away_team',
    })

    # Keep only what we need
    cols = ['date', 'home_team', 'away_team', 'league', 'draw_odds']
    df = df[[c for c in cols if c in df.columns]].copy()

    # Report odds coverage
    with_odds    = df['draw_odds'].notna().sum() if 'draw_odds' in df.columns else 0
    without_odds = len(df) - with_odds
    print(f"   {with_odds} fixtures with odds, {without_odds} without")

    df = df.sort_values('date').reset_index(drop=True)

    # Save
    output_path = Path('data/raw/upcoming_fixtures.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"💾 Saved to: {output_path}")

    # Summary by league
    print("\n📊 FIXTURES BY LEAGUE:")
    for league in sorted(df['league'].unique()):
        subset = df[df['league'] == league]
        if 'draw_odds' in subset.columns and subset['draw_odds'].notna().any():
            odds_str = f"avg odds {subset['draw_odds'].mean():.2f}"
        else:
            odds_str = "no odds yet"
        print(f"   {league:25s} {len(subset):2d} fixtures  ({odds_str})")

    # Summary by date
    print("\n📅 FIXTURES BY DATE:")
    for date in df['date'].dt.date.unique():
        count = len(df[df['date'].dt.date == date])
        print(f"   {pd.Timestamp(date).strftime('%A, %d %B'):30s} {count:2d} fixtures")

    print("="*70)
    return df


def clear_cache():
    if CACHE_FILE.exists():
        os.remove(CACHE_FILE)
    if CACHE_TIMESTAMP_FILE.exists():
        os.remove(CACHE_TIMESTAMP_FILE)
    print("✅ Cache cleared")


def main():
    clear_cache()
    fixtures = fetch_upcoming_fixtures(use_cache=False)

    if fixtures is not None:
        print(f"\n✅ SUCCESS - {len(fixtures)} fixtures ready")
        if TEST_MODE:
            print("ℹ️  Running in TEST MODE (past fixtures)")
            print("   Set TEST_MODE = False when real fixtures are available")
    else:
        print("\n❌ No fixtures returned")

    input("\n\nPress ENTER to exit...")


if __name__ == "__main__":
    main()