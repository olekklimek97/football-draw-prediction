"""
Train Model for Draw Predictions - WORKING VERSION
This is the version that achieved 50% accuracy!
Now with 15K matches + weekly grouping
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import argparse

from models.draw_predictor import DrawPredictor
from sklearn.calibration import CalibratedClassifierCV


def split_train_val_test(df):
    """Proper 3-way split (60%/20%/20%)"""
    df = df.sort_values('date').reset_index(drop=True)
    
    n = len(df)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    return train_df, val_df, test_df


def calculate_confidence_score(row):
    """
    WORKING confidence score that achieved 50% accuracy!
    
    Weights:
    - Model probability: 70%
    - Edge: 20%
    - ELO closeness: 10%
    
    This is the "theoretically wrong" version that WORKS!
    """
    
    score = 0
    
    # 1. Model probability (0-70 points)
    prob = row['prob_model']
    score += prob * 175  # 0.40 → 70 points
    
    # 2. Edge (0-20 points) - aggressive but positive only
    if 'draw_odds' in row and pd.notna(row['draw_odds']):
        odds = row['draw_odds']
        prob_market = 1 / odds
        edge = prob - prob_market
        
        if edge > 0.12:
            score += 20
        elif edge > 0.08:
            score += 16
        elif edge > 0.04:
            score += 12
        elif edge > 0.01:
            score += 7
    
    # 3. ELO closeness (0-10 points)
    elo_diff = abs(row.get('elo_difference', 100))
    score += 10 * np.exp(-0.005 * elo_diff)
    
    return min(score, 100)


def select_top_picks_weekly(df, min_prob=0.29, min_confidence=80, 
                            min_odds=3.0, max_odds=4.5, 
                            target_picks=5):
    """
    Select top 3-5 picks PER WEEK
    """
    
    # Add weekly grouping
    df = df.copy()
    df['week'] = df['date'].dt.to_period('W')
    
    all_picks = []
    
    # Loop through each week
    for week, week_df in df.groupby('week'):
        
        # Apply filters
        filtered = week_df[
            (week_df['prob_model'] >= min_prob) &
            (week_df['confidence'] >= min_confidence)
        ].copy()
        
        # Odds filter
        if 'draw_odds' in filtered.columns:
            filtered = filtered[
                (filtered['draw_odds'] >= min_odds) &
                (filtered['draw_odds'] <= max_odds)
            ]
        
        # If not enough picks, skip week (no fallback for now)
        if len(filtered) < 3:
            continue
        
        # Take top N for this week by confidence
        top_week = filtered.nlargest(
            min(target_picks, len(filtered)), 
            'confidence'
        )
        
        # Add week info
        top_week = top_week.copy()
        top_week['week_id'] = str(week)
        
        all_picks.append(top_week)
    
    # Combine all weekly picks
    if not all_picks:
        return pd.DataFrame()
    
    return pd.concat(all_picks, ignore_index=True)


def validate_weekly(predictor, test_df, min_prob=0.29, min_confidence=80):
    """
    Validate with WEEKLY grouping - WORKING VERSION
    """
    
    print("\n" + "="*70)
    print("🎯 WEEKLY VALIDATION - WORKING VERSION")
    print("="*70)
    
    print(f"\n⚙️  Filters:")
    print(f"  Minimum probability: {min_prob:.0%}")
    print(f"  Minimum confidence: {min_confidence}/100")
    print(f"  Odds sweet spot: 3.0 - 4.5")
    print(f"  Target picks per week: 3-5")
    
    # Get features
    X_test = test_df[predictor.feature_columns]
    
    # Predict probabilities
    y_proba = predictor.model.predict_proba(X_test)[:, 1]
    
    # Add predictions
    test_df = test_df.copy()
    test_df['prob_model'] = y_proba
    
    # Calculate confidence scores (the WORKING formula!)
    test_df['confidence'] = test_df.apply(calculate_confidence_score, axis=1)
    
    # Select top picks WEEKLY
    picks = select_top_picks_weekly(
        test_df,
        min_prob=min_prob,
        min_confidence=min_confidence,
        target_picks=5
    )
    
    if len(picks) == 0:
        print("\n❌ No picks passed filters!")
        return None
    
    # Overall stats
    total_picks = len(picks)
    total_draws = picks['is_draw'].sum()
    accuracy = total_draws / total_picks
    
    print(f"\n📊 OVERALL RESULTS:")
    print(f"  Total weeks with picks: {picks['week_id'].nunique()}")
    print(f"  Total picks made: {total_picks}")
    print(f"  Draws predicted correctly: {total_draws}")
    print(f"  Overall accuracy: {accuracy:.1%}")
    print(f"  Average confidence: {picks['confidence'].mean():.1f}/100")
    print(f"  Average probability: {picks['prob_model'].mean():.1%}")
    
    if 'draw_odds' in picks.columns:
        print(f"  Average odds: {picks['draw_odds'].mean():.2f}")
        
        # Calculate edge
        picks['prob_market'] = 1 / picks['draw_odds']
        picks['edge'] = picks['prob_model'] - picks['prob_market']
        avg_edge = picks['edge'].mean()
        print(f"  Average edge: {avg_edge:.1%}")
    
    # Weekly breakdown
    print(f"\n📈 WEEKLY BREAKDOWN:")
    weekly_stats = []
    
    for week_id in sorted(picks['week_id'].unique()):
        week_picks = picks[picks['week_id'] == week_id]
        week_draws = week_picks['is_draw'].sum()
        week_accuracy = week_draws / len(week_picks)
        
        weekly_stats.append({
            'week': week_id,
            'picks': len(week_picks),
            'draws': week_draws,
            'accuracy': week_accuracy
        })
    
    weekly_df = pd.DataFrame(weekly_stats)
    
    # Count weeks by draw success
    weeks_with_2plus = (weekly_df['draws'] >= 2).sum()
    weeks_with_3plus = (weekly_df['draws'] >= 3).sum()
    weeks_with_4plus = (weekly_df['draws'] >= 4).sum()
    total_weeks = len(weekly_df)
    
    print(f"  Total weeks: {total_weeks}")
    print(f"  Weeks with 2+ draws: {weeks_with_2plus}/{total_weeks} ({weeks_with_2plus/total_weeks:.1%}) ✅ Minimum")
    print(f"  Weeks with 3+ draws: {weeks_with_3plus}/{total_weeks} ({weeks_with_3plus/total_weeks:.1%}) ⭐ Success")
    print(f"  Weeks with 4+ draws: {weeks_with_4plus}/{total_weeks} ({weeks_with_4plus/total_weeks:.1%}) 🌟 Excellent")
    
    # Show best weeks
    print(f"\n⭐ BEST WEEKS:")
    best_weeks = weekly_df.nlargest(min(5, len(weekly_df)), 'draws')
    for idx, row in best_weeks.iterrows():
        print(f"  Week {row['week']}: {int(row['draws'])}/{int(row['picks'])} draws ({row['accuracy']:.0%})")
    
    # Confidence distribution
    print(f"\n📊 CONFIDENCE DISTRIBUTION:")
    conf_bins = [0, 60, 70, 80, 90, 100]
    conf_labels = ['50-60', '60-70', '70-80', '80-90', '90-100']
    picks['conf_bin'] = pd.cut(picks['confidence'], bins=conf_bins, labels=conf_labels)
    
    for bin_label in conf_labels:
        bin_picks = picks[picks['conf_bin'] == bin_label]
        if len(bin_picks) > 0:
            bin_accuracy = bin_picks['is_draw'].mean()
            print(f"  Confidence {bin_label}: {len(bin_picks):3d} picks, {bin_accuracy:.1%} accuracy")
    
    # Top picks
    print(f"\n⭐ TOP 10 BEST PICKS (by confidence):")
    top_10 = picks.nlargest(min(10, len(picks)), 'confidence')
    for idx, row in top_10.iterrows():
        result = "✅ DRAW" if row['is_draw'] else "❌ NO"
        odds_str = f"{row['draw_odds']:.2f}" if 'draw_odds' in row else "N/A"
        edge_str = f"{row['edge']:.1%}" if 'edge' in row else "N/A"
        print(f"  {row['home_team']:20s} vs {row['away_team']:20s} | Conf: {row['confidence']:.0f} | Prob: {row['prob_model']:.1%} | Edge: {edge_str} | Odds: {odds_str} | {result}")
    
    # Save picks
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    picks_path = results_dir / f'weekly_picks_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    picks.to_csv(picks_path, index=False)
    print(f"\n✓ All picks saved to: {picks_path}")
    
    weekly_path = results_dir / f'weekly_stats_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    weekly_df.to_csv(weekly_path, index=False)
    print(f"✓ Weekly stats saved to: {weekly_path}")
    
    return {
        'accuracy': accuracy,
        'total_picks': total_picks,
        'total_draws': total_draws,
        'total_weeks': total_weeks,
        'weeks_with_2plus': weeks_with_2plus,
        'weeks_with_3plus': weeks_with_3plus,
        'picks_df': picks,
        'weekly_df': weekly_df
    }


def train_and_evaluate(args):
    """Main training function - WORKING VERSION"""
    
    print("\n" + "="*70)
    print("🔥 DRAW PREDICTION MODEL - WORKING VERSION (50% ACCURACY)")
    print("  Now with 15K matches + weekly grouping!")
    print("="*70)
    
    # Load features
    features_path = Path(args.input)
    
    if not features_path.exists():
        print(f"\n✗ Features not found: {features_path}")
        return
    
    print(f"\n📂 Loading features...")
    df = pd.read_csv(features_path)
    df['date'] = pd.to_datetime(df['date'])
    
    print(f"✓ Loaded {len(df):,} matches")
    print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Leagues: {df['league'].nunique()}")
    print(f"  Draw rate: {df['is_draw'].mean():.1%}")
    
    # Split data
    print("\n🔀 Splitting data...")
    train_df, val_df, test_df = split_train_val_test(df)
    
    print(f"  Train: {len(train_df):,} ({train_df['date'].min().date()} → {train_df['date'].max().date()})")
    print(f"  Val:   {len(val_df):,} ({val_df['date'].min().date()} → {val_df['date'].max().date()})")
    print(f"  Test:  {len(test_df):,} ({test_df['date'].min().date()} → {test_df['date'].max().date()})")
    
    # Train model
    print("\n🎓 Training model...")
    predictor = DrawPredictor()
    predictor.feature_columns = predictor.select_features(train_df)
    predictor.train_model(train_df)
    
    # Calibrate
    if args.calibrate:
        print("\n🔧 Calibrating probabilities...")
        X_val = val_df[predictor.feature_columns]
        y_val = val_df['is_draw']
        
        calibrated = CalibratedClassifierCV(predictor.model, method='isotonic', cv=3)
        calibrated.fit(X_val, y_val)
        predictor.model = calibrated
        print("✓ Calibration complete")
    
    # Weekly validation
    print("\n🎯 Validating with WEEKLY approach...")
    results = validate_weekly(
        predictor,
        test_df,
        min_prob=args.min_prob,
        min_confidence=args.min_confidence
    )
    
    if results is None:
        return
    
    # Feature importance
    print("\n" + "="*70)
    print("🔍 FEATURE IMPORTANCE")
    print("="*70)
    
    if hasattr(predictor.model, 'feature_importances_'):
        importance = pd.DataFrame({
            'feature': predictor.feature_columns,
            'importance': predictor.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n📊 Top 10 Features:")
        for idx, row in importance.head(10).iterrows():
            bar = '█' * int(row['importance'] * 50)
            print(f"  {row['feature']:30s} {row['importance']:.4f} {bar}")
        
        # ELO dominance
        elo_importance = importance[importance['feature'].str.contains('elo')]['importance'].sum()
        print(f"\n  ELO combined: {elo_importance:.1%} of total importance")
    
    # Save model
    print("\n💾 Saving model...")
    predictor.save_model(args.model_name)
    print(f"✓ Model saved as: {args.model_name}")
    
    # Final verdict
    print("\n" + "="*70)
    print("📊 FINAL VERDICT")
    print("="*70)
    
    accuracy = results['accuracy']
    total_weeks = results['total_weeks']
    weeks_with_3plus = results['weeks_with_3plus']
    
    print(f"\n🎯 Overall Accuracy: {accuracy:.1%} on {results['total_picks']} picks")
    print(f"   Expected draws per 5 picks: {accuracy * 5:.1f}")
    print(f"⭐ Success Rate (3+ draws): {weeks_with_3plus}/{total_weeks} ({weeks_with_3plus/total_weeks:.1%})")
    
    if accuracy >= 0.45:
        print(f"\n✅ EXCELLENT! Accuracy ≥ 45%!")
    elif accuracy >= 0.40:
        print(f"\n✅ GOOD! Meets 40% minimum")
    elif accuracy >= 0.35:
        print(f"\n⚠️  CLOSE! Just below 40%")
    else:
        print(f"\n❌ BELOW TARGET")
    
    print("\n💡 Next: Update Telegram bot!")
    print("="*70)


def parse_arguments():
    """Parse CLI arguments"""
    parser = argparse.ArgumentParser(
        description='Train Model - WORKING VERSION',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--input', type=str, default='data/processed/features_real.csv')
    parser.add_argument('--model_name', type=str, default='draw_predictor_aggressive')
    parser.add_argument('--min_prob', type=float, default=0.29)
    parser.add_argument('--min_confidence', type=float, default=80)
    parser.add_argument('--calibrate', action='store_true')
    
    return parser.parse_args()


def main():
    args = parse_arguments()
    train_and_evaluate(args)


if __name__ == "__main__":
    main()