"""
Demo Data Generator
Creates synthetic football match data for testing
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from models.draw_predictor import DrawPredictor


def generate_demo_matches(n_matches=1000):
    """
    Generate synthetic football matches with realistic draw rates
    """
    print(f"\n🎲 Generating {n_matches} demo matches...")
    
    # Leagues with realistic draw rates
    leagues = {
        'Premier League': 0.26,
        'La Liga': 0.28,
        'Bundesliga': 0.24,
        'Serie A': 0.25,
        'Ligue 1': 0.27
    }
    
    # Teams per league
    teams = {
        'Premier League': ['Arsenal', 'Chelsea', 'Liverpool', 'Man City', 'Man Utd', 'Tottenham'],
        'La Liga': ['Barcelona', 'Real Madrid', 'Atletico', 'Sevilla', 'Valencia', 'Villarreal'],
        'Bundesliga': ['Bayern', 'Dortmund', 'Leipzig', 'Leverkusen', 'Frankfurt', 'Gladbach'],
        'Serie A': ['Juventus', 'Inter', 'AC Milan', 'Napoli', 'Roma', 'Lazio'],
        'Ligue 1': ['PSG', 'Marseille', 'Lyon', 'Monaco', 'Lille', 'Nice']
    }
    
    matches = []
    start_date = datetime(2023, 8, 1)
    
    for i in range(n_matches):
        # Random league
        league = np.random.choice(list(leagues.keys()))
        league_draw_rate = leagues[league]
        
        # Random teams
        home_team = np.random.choice(teams[league])
        away_team = np.random.choice([t for t in teams[league] if t != home_team])
        
        # Date - random distribution over ~1.5 seasons
        days_offset = np.random.randint(0, 400)
        match_date = start_date + timedelta(days=days_offset)
        
        # Team strengths (random)
        home_strength = np.random.uniform(0.3, 0.8)
        away_strength = np.random.uniform(0.3, 0.8)
        
        # Features
        home_draw_rate = np.random.uniform(0.15, 0.35)
        away_draw_rate = np.random.uniform(0.15, 0.35)
        combined_draw_rate = (home_draw_rate + away_draw_rate) / 2
        
        home_goals_avg = np.random.uniform(1.0, 2.5)
        away_goals_avg = np.random.uniform(0.8, 2.0)
        
        goal_diff = abs(home_goals_avg - away_goals_avg)
        goal_balance = 1 - min(goal_diff / 2.0, 1.0)
        
        defensive_strength = (home_strength + away_strength) / 2
        
        # H2H
        h2h_matches = np.random.randint(3, 10)
        h2h_draws = np.random.randint(0, h2h_matches)
        h2h_draw_rate = h2h_draws / h2h_matches if h2h_matches > 0 else 0.25
        
        # Date features
        month = match_date.month
        day_of_week = match_date.weekday()
        is_weekend = 1 if day_of_week >= 5 else 0
        
        # Determine if draw (based on features + randomness)
        draw_probability = (
            0.3 * combined_draw_rate +
            0.3 * goal_balance +
            0.2 * league_draw_rate +
            0.2 * h2h_draw_rate
        )
        
        # Add some randomness
        draw_probability = np.clip(draw_probability + np.random.normal(0, 0.1), 0.1, 0.5)
        
        is_draw = 1 if np.random.random() < draw_probability else 0
        
        # Draw odds (inverse of probability with bookmaker margin)
        true_odds = 1 / draw_probability
        draw_odds = true_odds * 1.05  # 5% bookmaker margin
        draw_odds = np.clip(draw_odds, 2.5, 5.0)
        
        matches.append({
            'date': match_date,
            'home_team': home_team,
            'away_team': away_team,
            'league': league,
            'home_recent_draws': np.random.randint(0, 3),
            'home_draw_rate': home_draw_rate,
            'home_avg_goals_scored': home_goals_avg,
            'home_avg_goals_conceded': np.random.uniform(0.8, 2.0),
            'away_recent_draws': np.random.randint(0, 3),
            'away_draw_rate': away_draw_rate,
            'away_avg_goals_scored': away_goals_avg,
            'away_avg_goals_conceded': np.random.uniform(0.8, 2.0),
            'combined_draw_rate': combined_draw_rate,
            'goal_difference_balance': goal_balance,
            'defensive_strength': defensive_strength,
            'h2h_matches': h2h_matches,
            'h2h_draws': h2h_draws,
            'h2h_draw_rate': h2h_draw_rate,
            'h2h_recent_draws': min(h2h_draws, 3),
            'league_draw_rate': league_draw_rate,
            'league_recent_draw_rate': league_draw_rate + np.random.uniform(-0.05, 0.05),
            'month': month,
            'day_of_week': day_of_week,
            'is_weekend': is_weekend,
            'is_draw': is_draw,
            'draw_odds': draw_odds
        })
    
    df = pd.DataFrame(matches)
    
    print(f"✓ Generated {len(df)} matches")
    print(f"\n📊 Draw Statistics:")
    for league in leagues.keys():
        league_matches = df[df['league'] == league]
        draw_rate = league_matches['is_draw'].mean()
        print(f"  {league:20s} {draw_rate:.1%} ({league_matches['is_draw'].sum()}/{len(league_matches)} draws)")
    
    print(f"\n  Overall: {df['is_draw'].mean():.1%}")
    
    return df


def main():
    """Generate demo data and train model"""
    
    print("\n" + "="*70)
    print("DEMO DATA GENERATOR & MODEL TRAINER")
    print("="*70)
    
    # Create directories
    Path('data/raw').mkdir(parents=True, exist_ok=True)
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    Path('models').mkdir(parents=True, exist_ok=True)
    
    # Generate matches
    df = generate_demo_matches(n_matches=1000)
    
    # Save raw data
    raw_path = Path('data/raw/demo_matches.csv')
    df.to_csv(raw_path, index=False)
    print(f"\n✓ Saved raw data to: {raw_path}")
    
    # Save processed features
    features_path = Path('data/processed/features.csv')
    df.to_csv(features_path, index=False)
    print(f"✓ Saved features to: {features_path}")
    
    # Train model
    print("\n" + "="*70)
    print("TRAINING MODEL")
    print("="*70)
    
    predictor = DrawPredictor()
    
    # Split data
    train_df, test_df = predictor.prepare_data(df, test_size=0.2)
    
    # Train
    predictor.train_model(train_df)
    
    # Evaluate
    metrics = predictor.evaluate(test_df)
    
    # Save model
    predictor.save_model('draw_predictor')
    
    print("\n" + "="*70)
    print("✅ SETUP COMPLETE!")
    print("="*70)
    print("\nYou can now run the Telegram bot!")
    print("Command: python telegram_bot.py")
    print("="*70)


if __name__ == "__main__":
    main()
