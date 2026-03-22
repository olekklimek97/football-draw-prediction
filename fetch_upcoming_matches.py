"""
Fetch upcoming matches from API-Football
"""
import os
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import time


API_KEY = "5f4d78a718mshc4b7a24a0b0ea9bp11eb2ajsnce8a026d1e76"
API_HOST = "api-football-v1.p.rapidapi.com"

# Map league IDs (API-Football uses different IDs)
LEAGUE_MAP = {
    'Premier League': 39,      # England
    'La Liga': 140,            # Spain
    'Bundesliga': 78,          # Germany
    'Serie A': 135,            # Italy
    'Ligue 1': 61,             # France
    'Eredivisie': 88,          # Netherlands
    'Primeira Liga': 94,       # Portugal
    'Super Lig': 203,          # Turkey
    'Super League': 197,       # Greece
    'Pro League': 144          # Belgium
}


def fetch_fixtures(league_id, season=2026):
    """
    Fetch upcoming fixtures for a league
    
    Free tier limit: 100 requests/day
    """
    
    url = "https://api-football-v1.p.rapidapi.com/v3/fixtures"
    
    headers = {
        "X-RapidAPI-Key": API_KEY,
        "X-RapidAPI-Host": API_HOST
    }
    
    # Get fixtures for next 7 days
    date_from = datetime.now().strftime('%Y-%m-%d')
    date_to = (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d')
    
    params = {
        'league': league_id,
        'season': season,
        'from': date_from,
        'to': date_to
    }
    
    try:
        response = requests.get(url, headers=headers, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            return data.get('response', [])
        else:
            print(f"❌ Error {response.status_code}: {response.text}")
            return []
            
    except Exception as e:
        print(f"❌ Request failed: {e}")
        return []


def parse_fixtures(fixtures, league_name):
    """Convert API response to our format"""
    
    matches = []
    
    for fixture in fixtures:
        try:
            match = {
                'date': fixture['fixture']['date'],
                'home_team': fixture['teams']['home']['name'],
                'away_team': fixture['teams']['away']['name'],
                'league': league_name,
                'fixture_id': fixture['fixture']['id'],
                'venue': fixture['fixture']['venue']['name'],
                'status': fixture['fixture']['status']['short']
            }
            
            # Get odds if available (not always in free tier)
            if 'odds' in fixture and fixture['odds']:
                # Try to get draw odds
                for bookmaker in fixture['odds'].get('bookmakers', []):
                    for bet in bookmaker.get('bets', []):
                        if bet['name'] == 'Match Winner':
                            for value in bet['values']:
                                if value['value'] == 'Draw':
                                    match['draw_odds'] = float(value['odd'])
                                    break
            
            matches.append(match)
            
        except Exception as e:
            print(f"⚠️ Error parsing fixture: {e}")
            continue
    
    return matches


def fetch_all_upcoming_matches():
    """
    Fetch upcoming matches from all leagues
    
    WARNING: Uses 10 API calls (10% of daily limit!)
    """
    
    if not API_KEY:
        print("❌ API_FOOTBALL_KEY not set!")
        print("   Set it: set API_FOOTBALL_KEY=your_key")
        return None
    
    print("\n" + "="*70)
    print("📥 FETCHING UPCOMING MATCHES FROM API-FOOTBALL")
    print("="*70)
    
    all_matches = []
    
    for league_name, league_id in LEAGUE_MAP.items():
        print(f"\n🔍 Fetching {league_name} (ID: {league_id})...")
        
        fixtures = fetch_fixtures(league_id)
        
        if fixtures:
            matches = parse_fixtures(fixtures, league_name)
            all_matches.extend(matches)
            print(f"✓ Found {len(matches)} upcoming matches")
        else:
            print(f"⚠️ No fixtures found")
        
        # Rate limiting: wait 1 second between requests
        time.sleep(1)
    
    if not all_matches:
        print("\n❌ No upcoming matches found!")
        return None
    
    # Convert to DataFrame
    df = pd.DataFrame(all_matches)
    df['date'] = pd.to_datetime(df['date'])
    
    print(f"\n" + "="*70)
    print(f"✅ TOTAL: {len(df)} upcoming matches")
    print(f"📅 Date range: {df['date'].min()} → {df['date'].max()}")
    print("="*70)
    
    # Save to file
    output_path = Path('data/raw/upcoming_matches.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✓ Saved to: {output_path}")
    
    return df


def main():
    """Fetch and display upcoming matches"""
    
    upcoming = fetch_all_upcoming_matches()
    
    if upcoming is not None:
        print("\n📊 UPCOMING MATCHES BY LEAGUE:")
        for league in upcoming['league'].unique():
            league_matches = upcoming[upcoming['league'] == league]
            print(f"  {league:25s} {len(league_matches):2d} matches")
        
        print("\n💡 Next: Run feature engineering on these matches!")
        print("   Then update bot to use them!")


if __name__ == "__main__":
    main()