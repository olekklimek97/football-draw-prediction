"""
Fetch upcoming fixtures from football-data.co.uk
FREE, has ODDS, all 10 leagues - WITH PROPER FILTERING & CACHING
"""
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import os


# ====================== CONFIG ======================
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
CACHE_FILE = Path('data/cache/fixtures_cache.csv')
CACHE_TIMESTAMP_FILE = Path('data/cache/fixtures_timestamp.txt')
CACHE_MAX_AGE_HOURS = 1  # Redownload after 1 hour
DAYS_AHEAD = 14  # Only show fixtures within next 14 days
# ====================================================


# Map their league codes to our names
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
    """Check if cached file exists and is recent enough"""
    
    if not CACHE_FILE.exists() or not CACHE_TIMESTAMP_FILE.exists():
        return False
    
    try:
        with open(CACHE_TIMESTAMP_FILE, 'r') as f:
            timestamp_str = f.read().strip()
        
        cache_time = datetime.fromisoformat(timestamp_str)
        age_hours = (datetime.now() - cache_time).total_seconds() / 3600
        
        if age_hours < CACHE_MAX_AGE_HOURS:
            print(f"✅ Using cached data (age: {age_hours:.1f} hours)")
            return True
        else:
            print(f"⚠️  Cache expired (age: {age_hours:.1f} hours > {CACHE_MAX_AGE_HOURS} hour limit)")
            return False
            
    except Exception as e:
        print(f"⚠️  Cache check failed: {e}")
        return False


def save_cache(df):
    """Save downloaded data to cache"""
    
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        
        # Save CSV
        df.to_csv(CACHE_FILE, index=False)
        
        # Save timestamp
        with open(CACHE_TIMESTAMP_FILE, 'w') as f:
            f.write(datetime.now().isoformat())
        
        print(f"💾 Cached for future use")
        
    except Exception as e:
        print(f"⚠️  Cache save failed: {e}")


def parse_date_flexible(date_str):
    """
    Parse date with multiple format support
    Handles both 2-digit and 4-digit years
    """
    
    if pd.isna(date_str):
        return None
    
    # Try different formats
    formats = [
        '%d/%m/%Y',  # 23/03/2026 (4-digit year)
        '%d/%m/%y',  # 23/03/26 (2-digit year)
        '%d-%m-%Y',  # 23-03-2026
        '%Y-%m-%d',  # 2026-03-23
    ]
    
    for fmt in formats:
        try:
            return pd.to_datetime(date_str, format=fmt)
        except:
            continue
    
    # Last resort: let pandas guess
    try:
        return pd.to_datetime(date_str)
    except:
        return None


def download_fixtures():
    """Download fixtures CSV from website"""
    
    print("⬇️  Downloading from football-data.co.uk...")
    
    try:
        df = pd.read_csv(FIXTURES_URL)
        print(f"✅ Downloaded {len(df)} total rows")
        
        # Save to cache
        save_cache(df)
        
        return df
        
    except Exception as e:
        print(f"❌ Download failed: {e}")
        
        # Try to use expired cache as fallback
        if CACHE_FILE.exists():
            print("⚠️  Using expired cache as fallback...")
            return pd.read_csv(CACHE_FILE)
        
        return None


def fetch_upcoming_fixtures(days_ahead=DAYS_AHEAD, use_cache=True):
    """
    Fetch upcoming fixtures from football-data.co.uk
    
    Args:
        days_ahead: Only return fixtures within next N days
        use_cache: If True, use cached data if available
    
    Returns:
        DataFrame with upcoming matches + odds
    """
    
    print("\n" + "="*70)
    print("📥 FETCHING UPCOMING FIXTURES FROM FOOTBALL-DATA.CO.UK")
    print("="*70)
    print(f"📅 Filter: Next {days_ahead} days only")
    print(f"🌐 Source: {FIXTURES_URL}")
    print()
    
    # Check cache first
    if use_cache and is_cache_valid():
        df = pd.read_csv(CACHE_FILE)
    else:
        df = download_fixtures()
        if df is None:
            return None
    
    print()
    
    # Filter for our leagues only
    df = df[df['Div'].isin(LEAGUE_MAP.keys())].copy()
    print(f"📊 Filtered to {len(df)} fixtures in our 10 leagues")
    
    if len(df) == 0:
        print("\n❌ No fixtures found for our leagues!")
        return None
    
    # Map league codes to names
    df['league'] = df['Div'].map(LEAGUE_MAP)
    
    # Parse date with flexible parser
    print(f"📅 Parsing dates...")
    df['date'] = df['Date'].apply(parse_date_flexible)
    
    # Remove rows with unparseable dates
    before_count = len(df)
    df = df[df['date'].notna()].copy()
    after_count = len(df)
    
    if before_count > after_count:
        print(f"⚠️  Removed {before_count - after_count} rows with invalid dates")
    
    # DEBUG: Show what dates we have BEFORE filtering
    print(f"\n🔍 DEBUG - Dates in CSV:")
    print(f"   Today: {pd.Timestamp.now().strftime('%Y-%m-%d')}")
    print(f"   Earliest fixture: {df['date'].min()}")
    print(f"   Latest fixture: {df['date'].max()}")
    print(f"   Sample dates from CSV:")
    for i, date in enumerate(df['date'].head(10), 1):
        print(f"      {i}. {date}")
    
    # DATE FILTER: Only upcoming matches within specified days
    now = pd.Timestamp.now()
    cutoff_date = now + pd.Timedelta(days=days_ahead)
    
    print(f"\n   Filter range: {now.strftime('%Y-%m-%d')} to {cutoff_date.strftime('%Y-%m-%d')}")
    print(f"   Looking for dates >= {now} AND <= {cutoff_date}")
    
    df = df[(df['date'] >= now) & (df['date'] <= cutoff_date)].copy()
    
    print(f"\n✅ Filtered to {len(df)} fixtures within next {days_ahead} days")
    
    if len(df) == 0:
        print(f"\n⚠️  No fixtures in next {days_ahead} days!")
        print(f"   Try increasing days_ahead parameter")
        return None
    
    # Rename columns to our format
    df = df.rename(columns={
        'HomeTeam': 'home_team',
        'AwayTeam': 'away_team',
        'BbAvD': 'draw_odds'  # Best Bet Average Draw odds
    })
    
    # Select relevant columns
    columns_to_keep = ['date', 'home_team', 'away_team', 'league', 'draw_odds']
    df = df[columns_to_keep].copy()
    
    # Remove matches without odds
    before_odds = len(df)
    df = df[df['draw_odds'].notna()].copy()
    after_odds = len(df)
    
    if before_odds > after_odds:
        print(f"⚠️  Removed {before_odds - after_odds} fixtures without draw odds")
    
    if len(df) == 0:
        print(f"\n⚠️  No fixtures with odds in next {days_ahead} days!")
        return None
    
    # Sort by date
    df = df.sort_values('date')
    
    print(f"\n📅 Date range: {df['date'].min().strftime('%Y-%m-%d')} → {df['date'].max().strftime('%Y-%m-%d')}")
    print(f"💰 All {len(df)} fixtures have draw odds! ✅")
    
    # Save to output
    output_path = Path('data/raw/upcoming_fixtures.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"\n💾 Saved to: {output_path}")
    
    # Show breakdown by league
    print("\n📊 FIXTURES BY LEAGUE:")
    for league in sorted(df['league'].unique()):
        count = len(df[df['league'] == league])
        avg_odds = df[df['league'] == league]['draw_odds'].mean()
        print(f"   {league:25s} {count:2d} fixtures (avg draw odds: {avg_odds:.2f})")
    
    # Show breakdown by date
    print("\n📅 FIXTURES BY DATE:")
    for date in df['date'].dt.date.unique()[:7]:  # Show first 7 days
        count = len(df[df['date'].dt.date == date])
        date_str = pd.Timestamp(date).strftime('%A, %d %B')
        print(f"   {date_str:30s} {count:2d} fixtures")
    
    print("="*70)
    
    return df


def clear_cache():
    """Clear cached data"""
    
    if CACHE_FILE.exists():
        os.remove(CACHE_FILE)
        print("✅ Cache cleared")
    
    if CACHE_TIMESTAMP_FILE.exists():
        os.remove(CACHE_TIMESTAMP_FILE)


def main():
    """Fetch upcoming fixtures"""
    
    # CLEAR CACHE FIRST!
    clear_cache()
    
    fixtures = fetch_upcoming_fixtures(days_ahead=14, use_cache=False)
    
    if fixtures is not None:
        print("\n✅ SUCCESS!")
        print(f"\n✓ Got {len(fixtures)} upcoming fixtures")
        print(f"✓ All have draw odds!")
        print(f"✓ Date range: next {DAYS_AHEAD} days")
        print(f"✓ Saved to: data/raw/upcoming_fixtures.csv")
        print(f"\n💡 Next step: Calculate features for these matches!")
    else:
        print("\n❌ Failed to fetch fixtures")
        print("\n💡 Possible fixes:")
        print("   1. Increase days_ahead (try 21 or 30)")
        print("   2. Check internet connection")
        print("   3. Clear cache: fetch_upcoming_fixtures(use_cache=False)")
    
    # Pause so window doesn't close
    input("\n\nPress ENTER to exit...")


if __name__ == "__main__":
    main()