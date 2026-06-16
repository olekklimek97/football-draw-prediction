"""
Fetch upcoming fixtures — triple source
========================================
1. PRIMARY:  The Odds API (free, reliable, has odds days ahead)
2. FALLBACK: football-data.co.uk fixtures.csv (legacy, sometimes slow)
3. MANUAL:   data/raw/upcoming_fixtures_manual.csv (user-prepared file)

Manual CSV format (minimum columns):
  Div,Date,Time,HomeTeam,AwayTeam
  D1,10/04/2026,20:30,Augsburg,Hoffenheim

Optional: B365D, AvgD or any odds column — if missing, runs without odds.

Setup for Odds API:
  1. Get a free API key from https://the-odds-api.com
  2. Create config.json in the project root:
     {"odds_api_key": "YOUR_KEY_HERE"}
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import os
import sys

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


# ====================== CONFIG ======================
CONFIG_FILE = Path('config.json')
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
MANUAL_CSV = Path('data/raw/upcoming_fixtures_manual.csv')
CACHE_FILE = Path('data/cache/fixtures_cache.csv')
CACHE_TIMESTAMP_FILE = Path('data/cache/fixtures_timestamp.txt')
CACHE_MAX_AGE_HOURS = 1
DAYS_AHEAD = 14
DAYS_BACK = 7
TEST_MODE = False
# ====================================================

# The Odds API sport keys → our league names
ODDS_API_LEAGUES = {
    'soccer_germany_bundesliga':     'Bundesliga',
    'soccer_spain_la_liga':          'La Liga',
    'soccer_italy_serie_a':          'Serie A',
    'soccer_france_ligue_one':       'Ligue 1',
    'soccer_netherlands_eredivisie': 'Eredivisie',
    'soccer_portugal_primeira_liga': 'Primeira Liga',
    'soccer_turkey_super_league':    'Super Lig',
    'soccer_epl':                    'Premier League',
    'soccer_belgium_first_div':      'Pro League',
    'soccer_greece_super_league':    'Super League',
}

# football-data.co.uk league code → our league names
LEGACY_LEAGUE_MAP = {
    'E0': 'Premier League',
    'SP1': 'La Liga',
    'D1': 'Bundesliga',
    'I1': 'Serie A',
    'F1': 'Ligue 1',
    'N1': 'Eredivisie',
    'P1': 'Primeira Liga',
    'T1': 'Super Lig',
    'G1': 'Super League',
    'B1': 'Pro League',
}

# Minimum fixtures from API/website to consider it "working"
# Jeśli strona zwróci mniej niż tyle meczy z naszych 10 lig, próbujemy manual CSV
MIN_FIXTURES_THRESHOLD = 5


def load_api_key():
    """Load The Odds API key from config.json"""
    if not CONFIG_FILE.exists():
        return None
    try:
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)
        key = config.get('odds_api_key', '').strip()
        if key and key != 'YOUR_KEY_HERE':
            return key
    except Exception as e:
        print(f"⚠️  Could not read {CONFIG_FILE}: {e}")
    return None


# ═══════════════════════════════════════════════════════════════════════
#  SOURCE 1: The Odds API (primary)
# ═══════════════════════════════════════════════════════════════════════

def fetch_from_odds_api(api_key, test_mode=False):
    """
    Fetch upcoming fixtures + draw odds from The Odds API.
    Returns DataFrame in standard format, or None on failure.
    """
    import urllib.request
    import urllib.error

    print("\n" + "="*70)
    print("📥 SOURCE 1: THE ODDS API (primary)")
    print("="*70)

    all_fixtures = []
    remaining = '?'

    for sport_key, league_name in ODDS_API_LEAGUES.items():
        url = (
            f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
            f"?apiKey={api_key}"
            f"&regions=eu"
            f"&markets=h2h"
            f"&oddsFormat=decimal"
            f"&dateFormat=iso"
        )

        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=15) as response:
                data = json.loads(response.read().decode())
                remaining = response.headers.get('x-requests-remaining', '?')

                if not data:
                    print(f"  {league_name:25s} — no upcoming fixtures")
                    continue

                count = 0
                for event in data:
                    home_team = event.get('home_team', '')
                    away_team = event.get('away_team', '')
                    commence  = event.get('commence_time', '')

                    if not home_team or not away_team:
                        continue

                    # Średnia kursów na remis ze wszystkich bukmacherów
                    draw_odds_list = []
                    for bookmaker in event.get('bookmakers', []):
                        for market in bookmaker.get('markets', []):
                            if market.get('key') == 'h2h':
                                for outcome in market.get('outcomes', []):
                                    if outcome.get('name') == 'Draw':
                                        price = outcome.get('price')
                                        if price and price > 0:
                                            draw_odds_list.append(price)

                    draw_odds = np.mean(draw_odds_list) if draw_odds_list else np.nan

                    try:
                        match_date = pd.to_datetime(commence)
                    except:
                        continue

                    all_fixtures.append({
                        'date':      match_date,
                        'home_team': home_team,
                        'away_team': away_team,
                        'league':    league_name,
                        'draw_odds': round(draw_odds, 2) if pd.notna(draw_odds) else np.nan,
                    })
                    count += 1

                odds_count = sum(1 for f in all_fixtures[-count:] if pd.notna(f['draw_odds'])) if count > 0 else 0
                print(f"  {league_name:25s} {count:2d} fixtures  ({odds_count} with odds)")

        except urllib.error.HTTPError as e:
            if e.code == 401:
                print(f"  ❌ Invalid API key!")
                return None
            elif e.code == 429:
                print(f"  ⚠️  Rate limited — skipping {league_name}")
                continue
            elif e.code == 422:
                print(f"  {league_name:25s} — not in season")
                continue
            else:
                print(f"  ⚠️  HTTP {e.code} for {league_name}")
                continue
        except Exception as e:
            print(f"  ⚠️  Error fetching {league_name}: {e}")
            continue

    print(f"\n   API credits remaining: {remaining}")

    if not all_fixtures:
        print("❌ No fixtures found from The Odds API")
        return None

    df = pd.DataFrame(all_fixtures)

    # Filtruj okno dat
    now = pd.Timestamp.now(tz='UTC')
    if test_mode:
        start = now - pd.Timedelta(days=DAYS_BACK)
        end   = now
    else:
        start = now.normalize()  # midnight today UTC
        end   = now + pd.Timedelta(days=DAYS_AHEAD)

    if df['date'].dt.tz is None:
        df['date'] = df['date'].dt.tz_localize('UTC')

    df = df[(df['date'] >= start) & (df['date'] <= end)].copy()
    df['date'] = df['date'].dt.tz_localize(None)
    df = df.sort_values('date').reset_index(drop=True)

    with_odds = df['draw_odds'].notna().sum()
    print(f"\n✅ {len(df)} fixtures in date window ({with_odds} with odds)")
    return df


# ═══════════════════════════════════════════════════════════════════════
#  SOURCE 2: football-data.co.uk (fallback)
# ═══════════════════════════════════════════════════════════════════════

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
    except:
        return False


def save_cache(df):
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CACHE_FILE, index=False)
        with open(CACHE_TIMESTAMP_FILE, 'w') as f:
            f.write(datetime.now().isoformat())
    except:
        pass


def fetch_from_football_data(test_mode=False, use_cache=True):
    """Fallback: fetch from football-data.co.uk fixtures.csv"""
    print("\n" + "="*70)
    print("📥 SOURCE 2: FOOTBALL-DATA.CO.UK (fallback)")
    print("="*70)
    print(f"🌐 Source: {FIXTURES_URL}")

    if use_cache and is_cache_valid():
        df = pd.read_csv(CACHE_FILE)
    else:
        try:
            df = pd.read_csv(FIXTURES_URL)
            print(f"✅ Downloaded {len(df)} total rows")
            save_cache(df)
        except Exception as e:
            print(f"❌ Download failed: {e}")
            if CACHE_FILE.exists():
                print("⚠️  Using expired cache as fallback...")
                df = pd.read_csv(CACHE_FILE)
            else:
                return None

    # Filtruj do naszych 10 lig
    df = df[df['Div'].isin(LEGACY_LEAGUE_MAP.keys())].copy()
    if len(df) == 0:
        print("❌ No fixtures found for our leagues!")
        return None

    df['league'] = df['Div'].map(LEGACY_LEAGUE_MAP)
    df['date']   = df['Date'].apply(parse_date_flexible)
    df = df[df['date'].notna()].copy()

    now = pd.Timestamp.now()
    if test_mode:
        start = now - pd.Timedelta(days=DAYS_BACK)
        end   = now
    else:
        # Zaczynamy od początku dzisiejszego dnia — łapiemy piątkowe mecze wieczorne
        start = now.normalize()  # midnight today
        end   = now + pd.Timedelta(days=DAYS_AHEAD)

    df = df[(df['date'] >= start) & (df['date'] <= end)].copy()
    print(f"✅ Matched {len(df)} fixtures in window")

    if len(df) == 0:
        return None

    # Najlepsze kursy
    odds_candidates = ['AvgD', 'B365D', 'PSD', 'BVD', 'BWD', 'BbAvD']
    chosen_odds_col = None
    for col in odds_candidates:
        if col in df.columns and df[col].notna().any():
            chosen_odds_col = col
            break

    if chosen_odds_col:
        df['draw_odds'] = df[chosen_odds_col]
        print(f"💰 Using odds column: {chosen_odds_col}")
    else:
        df['draw_odds'] = np.nan

    df = df.rename(columns={'HomeTeam': 'home_team', 'AwayTeam': 'away_team'})
    cols = ['date', 'home_team', 'away_team', 'league', 'draw_odds']
    df = df[[c for c in cols if c in df.columns]].copy()
    df = df.sort_values('date').reset_index(drop=True)

    with_odds = df['draw_odds'].notna().sum()
    print(f"   {with_odds} with odds, {len(df) - with_odds} without")
    return df


# ═══════════════════════════════════════════════════════════════════════
#  SOURCE 3: Manual CSV file (last resort)
# ═══════════════════════════════════════════════════════════════════════

def fetch_from_manual_csv(manual_path=None, test_mode=False):
    """
    Ostatnia deska ratunku — czyta plik CSV przygotowany ręcznie.
    
    Akceptuje formaty:
      A) football-data.co.uk style: Div,Date,Time,HomeTeam,AwayTeam[,B365D,AvgD,...]
      B) Nasz wewnętrzny format:    date,home_team,away_team,league,draw_odds
    
    Kolumna Div jest mapowana na league przez LEGACY_LEAGUE_MAP.
    Brak kursów = NaN (pipeline obsługuje to automatycznie).
    """
    csv_path = Path(manual_path) if manual_path else MANUAL_CSV

    print("\n" + "="*70)
    print("📥 SOURCE 3: MANUAL CSV FILE (last resort)")
    print("="*70)
    print(f"📂 Looking for: {csv_path}")

    if not csv_path.exists():
        print(f"❌ Manual file not found: {csv_path}")
        print(f"   Create it with columns: Div,Date,Time,HomeTeam,AwayTeam")
        print(f"   Example row: D1,10/04/2026,20:30,Augsburg,Hoffenheim")
        return None

    try:
        df = pd.read_csv(csv_path)
        print(f"✅ Loaded {len(df)} rows from manual file")
    except Exception as e:
        print(f"❌ Failed to read {csv_path}: {e}")
        return None

    if len(df) == 0:
        print("❌ Manual file is empty!")
        return None

    # ── Rozpoznaj format pliku ──────────────────────────────────────────
    has_div = 'Div' in df.columns
    has_league = 'league' in df.columns

    if has_div:
        # Format A: football-data.co.uk style
        print("   Format: football-data.co.uk style (Div column detected)")

        # Mapuj Div → league
        df = df[df['Div'].isin(LEGACY_LEAGUE_MAP.keys())].copy()
        if len(df) == 0:
            print("❌ No rows match our league codes (E0, SP1, D1, I1, F1, N1, P1, T1, G1, B1)")
            return None
        df['league'] = df['Div'].map(LEGACY_LEAGUE_MAP)

        # Parsuj datę
        df['date'] = df['Date'].apply(parse_date_flexible)
        df = df[df['date'].notna()].copy()

        # Szukaj kursów
        odds_candidates = ['AvgD', 'B365D', 'PSD', 'BVD', 'BWD', 'BbAvD']
        chosen_odds_col = None
        for col in odds_candidates:
            if col in df.columns and df[col].notna().any():
                chosen_odds_col = col
                break

        if chosen_odds_col:
            df['draw_odds'] = pd.to_numeric(df[chosen_odds_col], errors='coerce')
            print(f"💰 Using odds column: {chosen_odds_col}")
        else:
            df['draw_odds'] = np.nan
            print("⚠️  No odds columns found — running without odds")

        # Rename kolumn
        df = df.rename(columns={'HomeTeam': 'home_team', 'AwayTeam': 'away_team'})

    elif has_league:
        # Format B: nasz wewnętrzny format
        print("   Format: internal (league column detected)")
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df[df['date'].notna()].copy()

        if 'draw_odds' not in df.columns:
            df['draw_odds'] = np.nan

    else:
        print("❌ Unrecognized format! Need either 'Div' or 'league' column.")
        print(f"   Found columns: {list(df.columns)}")
        return None

    # ── Filtruj okno dat ────────────────────────────────────────────────
    now = pd.Timestamp.now()
    if test_mode:
        start = now - pd.Timedelta(days=DAYS_BACK)
        end   = now
    else:
        # Dla pliku manualnego — szersze okno (od dziś minus 1 dzień do przodu)
        # bo mecze mogą być już dziś wieczorem
        start = now - pd.Timedelta(days=1)
        end   = now + pd.Timedelta(days=DAYS_AHEAD)

    df = df[(df['date'] >= start) & (df['date'] <= end)].copy()
    print(f"📅 Date window: {start.strftime('%Y-%m-%d')} → {end.strftime('%Y-%m-%d')}")
    print(f"✅ {len(df)} fixtures in window")

    if len(df) == 0:
        print("⚠️  No fixtures in date window!")
        return None

    # ── Ustandaryzuj output ─────────────────────────────────────────────
    cols = ['date', 'home_team', 'away_team', 'league', 'draw_odds']
    df = df[[c for c in cols if c in df.columns]].copy()
    df['draw_odds'] = pd.to_numeric(df['draw_odds'], errors='coerce')
    df = df.sort_values('date').reset_index(drop=True)

    with_odds = df['draw_odds'].notna().sum()
    without_odds = len(df) - with_odds
    print(f"   {with_odds} with odds, {without_odds} without")

    if without_odds > 0 and with_odds == 0:
        print("   ℹ️  No odds = confidence score uses only model probability + ELO")
        print("   ℹ️  Edge calculation will be skipped (N/A)")

    return df


# ═══════════════════════════════════════════════════════════════════════
#  MAIN: try source 1 → source 2 → source 3
# ═══════════════════════════════════════════════════════════════════════

def fetch_upcoming_fixtures(days_ahead=DAYS_AHEAD, days_back=DAYS_BACK,
                            test_mode=TEST_MODE, use_cache=True):
    """
    Fetch fixtures from best available source.
    Order: Odds API → football-data.co.uk → manual CSV
    Returns DataFrame or None.
    """

    api_key = load_api_key()
    df = None
    source_used = None

    # ── Source 1: The Odds API ───────────────────────────────────────────
    if api_key:
        print(f"🔑 API key loaded from {CONFIG_FILE}")
        df = fetch_from_odds_api(api_key, test_mode=test_mode)

        if df is not None and len(df) >= MIN_FIXTURES_THRESHOLD:
            source_used = "The Odds API"
            print(f"\n✅ Got {len(df)} fixtures from The Odds API")
        else:
            if df is not None and len(df) > 0:
                print(f"\n⚠️  Only {len(df)} fixtures from Odds API (below threshold of {MIN_FIXTURES_THRESHOLD})")
            else:
                print(f"\n⚠️  The Odds API returned no fixtures")
            df = None
    else:
        print(f"\n⚠️  No API key found in {CONFIG_FILE}")
        print(f"   To use The Odds API (recommended):")
        print(f"   1. Sign up at https://the-odds-api.com (free)")
        print(f'   2. Create config.json: {{"odds_api_key": "YOUR_KEY"}}')

    # ── Source 2: football-data.co.uk ────────────────────────────────────
    if df is None:
        print(f"\n   Trying football-data.co.uk...")
        df = fetch_from_football_data(test_mode=test_mode, use_cache=use_cache)

        if df is not None and len(df) >= MIN_FIXTURES_THRESHOLD:
            source_used = "football-data.co.uk"
            print(f"\n✅ Got {len(df)} fixtures from football-data.co.uk")
        else:
            if df is not None and len(df) > 0:
                print(f"\n⚠️  Only {len(df)} fixtures from website (below threshold of {MIN_FIXTURES_THRESHOLD})")
            df = None

    # ── Source 3: Manual CSV ─────────────────────────────────────────────
    if df is None:
        print(f"\n   Trying manual CSV file...")
        df = fetch_from_manual_csv(test_mode=test_mode)

        if df is not None and len(df) > 0:
            source_used = f"manual CSV ({MANUAL_CSV})"
            print(f"\n✅ Got {len(df)} fixtures from manual CSV")

    # ── Brak danych z żadnego źródła ────────────────────────────────────
    if df is None or len(df) == 0:
        print("\n" + "="*70)
        print("❌ NO FIXTURES FROM ANY SOURCE!")
        print("="*70)
        if not test_mode:
            print("   Options:")
            print(f"   1. Wait — football-data.co.uk may post fixtures later")
            print(f"   2. Create manual file: {MANUAL_CSV}")
            print(f"      Format: Div,Date,Time,HomeTeam,AwayTeam")
            print(f"      Example: D1,10/04/2026,20:30,Augsburg,Hoffenheim")
        return None

    # ── Zapis i podsumowanie ─────────────────────────────────────────────
    output_path = Path('data/raw/upcoming_fixtures.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n💾 Saved to: {output_path}")
    print(f"📡 Source: {source_used}")

    # Podsumowanie po ligach
    print(f"\n📊 FIXTURES BY LEAGUE:")
    for league in sorted(df['league'].unique()):
        subset = df[df['league'] == league]
        if subset['draw_odds'].notna().any():
            odds_str = f"avg odds {subset['draw_odds'].mean():.2f}"
        else:
            odds_str = "no odds"
        print(f"   {league:25s} {len(subset):2d} fixtures  ({odds_str})")

    # Podsumowanie po datach
    print(f"\n📅 FIXTURES BY DATE:")
    for date in sorted(df['date'].dt.date.unique()):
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
        print(f"\n✅ SUCCESS — {len(fixtures)} fixtures ready")
        print(f"💡 Next: python predict_upcoming.py")
    else:
        print("\n❌ No fixtures returned")

    input("\nPress ENTER to exit...")


if __name__ == "__main__":
    main()