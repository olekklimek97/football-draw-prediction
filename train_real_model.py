"""
Train Model for TOP-5 DRAW PICKS - AGGRESSIVE VERSION
Based on user feedback: more aggressive, more picks, simpler validation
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


def calculate_aggressive_score(row):
    """
    AGGRESSIVE confidence score (0-100)
    
    Weights:
    - Model probability: 70% (ML is king!)
    - Edge: 20% (aggressive, only positive)
    - ELO closeness: 10% (smooth formula)
    
    League rate removed (too weak)
    Negative edge gets 0 points (not penalized, just ignored)
    """
    
    score = 0
    
    # 1. Model probability (0-70 points) - DOMINANT!
    prob = row['prob_model']
    score += prob * 175  # 0.40 → 70 points, 0.50 → 87.5 points
    
    # 2. Edge (0-20 points) - AGGRESSIVE but still positive only!
    if 'draw_odds' in row and pd.notna(row['draw_odds']):
        odds = row['draw_odds']
        prob_market = 1 / odds
        edge = prob - prob_market
        
        # Only reward POSITIVE edge
        if edge > 0.12:
            score += 20
        elif edge > 0.08:
            score += 16
        elif edge > 0.04:
            score += 12
        elif edge > 0.01:
            score += 7  # Small positive edge
        # edge <= 0 → 0 points (no penalty, no reward)
    
    # 3. ELO closeness (0-10 points) - smooth exponential
    elo_diff = abs(row.get('elo_difference', 100))
    score += 10 * np.exp(-0.005 * elo_diff)
    
    return min(score, 100)


def select_top_picks(df, min_prob=0.29, min_confidence=52, min_odds=3.0, max_odds=4.5, max_picks=5):
    """
    Select top picks with relaxed filters
    
    Filters:
    - Minimum probability: 0.29 (instead of 0.28 - slightly safer)
    - Minimum confidence: 52/100
    - Odds sweet spot: 3.0 - 4.5 (best value range)
    - Max picks: flexible (3-5)
    """
    
    # Apply filters
    filtered = df[
        (df['prob_model'] >= min_prob) &
        (df['confidence'] >= min_confidence)
    ].copy()
    
    # Odds filter (sweet spot)
    if 'draw_odds' in filtered.columns:
        filtered = filtered[
            (filtered['draw_odds'] >= min_odds) &
            (filtered['draw_odds'] <= max_odds)
        ]
    
    # Sort by confidence and take top N (flexible)
    top_picks = filtered.nlargest(max_picks, 'confidence')
    
    return top_picks


def validate_simple(predictor, test_df, min_prob=0.29, min_confidence=52):
    """
    SIMPLE validation - just overall stats, no weekly splits
    """
    
    print("\n" + "="*70)
    print("🎯 SIMPLE VALIDATION - OVERALL PERFORMANCE")
    print("="*70)
    
    print(f"\n⚙️  Filters:")
    print(f"  Minimum probability: {min_prob:.0%}")
    print(f"  Minimum confidence: {min_confidence}/100")
    print(f"  Odds sweet spot: 3.0 - 4.5")
    
    # Get features
    X_test = test_df[predictor.feature_columns]
    
    # Predict probabilities
    y_proba = predictor.model.predict_proba(X_test)[:, 1]
    
    # Add predictions
    test_df = test_df.copy()
    test_df['prob_model'] = y_proba
    
    # Calculate confidence scores
    test_df['confidence'] = test_df.apply(calculate_aggressive_score, axis=1)
    
    # Select all qualifying picks
    picks = select_top_picks(
        test_df,
        min_prob=min_prob,
        min_confidence=min_confidence,
        max_picks=len(test_df)  # Get ALL qualifying picks
    )
    
    if len(picks) == 0:
        print("\n❌ No picks passed filters!")
        return None
    
    # Overall stats
    total_picks = len(picks)
    total_draws = picks['is_draw'].sum()
    accuracy = total_draws / total_picks
    
    print(f"\n📊 OVERALL RESULTS:")
    print(f"  Total qualifying picks: {total_picks}")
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
    
    # Distribution of results
    print(f"\n📈 CONFIDENCE DISTRIBUTION:")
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
    top_10 = picks.nlargest(10, 'confidence')
    for idx, row in top_10.iterrows():
        result = "✅ DRAW" if row['is_draw'] else "❌ NO"
        odds_str = f"{row['draw_odds']:.2f}" if 'draw_odds' in row else "N/A"
        print(f"  {row['home_team']:20s} vs {row['away_team']:20s} | Conf: {row['confidence']:.0f} | Prob: {row['prob_model']:.1%} | Odds: {odds_str} | {result}")
    
    # Save picks
    picks_path = Path('results') / f'aggressive_picks_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    picks_path.parent.mkdir(exist_ok=True)
    picks.to_csv(picks_path, index=False)
    print(f"\n✓ All picks saved to: {picks_path}")
    
    return {
        'accuracy': accuracy,
        'total_picks': total_picks,
        'total_draws': total_draws,
        'picks_df': picks
    }


def train_and_evaluate_aggressive(args):
    """Main training function - aggressive version"""
    
    print("\n" + "="*70)
    print("🔥 AGGRESSIVE MODEL TRAINING")
    print("  70% prob_model + 20% edge + 10% ELO")
    print("  Relaxed filters, more picks, simpler validation")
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
    
    # Simple validation
    print("\n🎯 Validating on test set...")
    results = validate_simple(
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
    total_picks = results['total_picks']
    
    print(f"\n🎯 Accuracy: {accuracy:.1%} on {total_picks} picks")
    print(f"   Expected draws per 5 picks: {accuracy * 5:.1f}")
    
    if accuracy >= 0.40:
        print(f"\n✅ GOOD! Meets minimum requirement (2/5 = 40%)")
        if accuracy >= 0.50:
            print(f"⭐ EXCELLENT! Above 50% - very strong performance!")
    elif accuracy >= 0.35:
        print(f"\n⚠️  CLOSE! Just below 40% target")
        print(f"   With more data or slight tuning could reach 40%+")
    else:
        print(f"\n❌ BELOW TARGET")
        print(f"   Consider: more features (xG) or different approach")
    
    print("\n💡 Next: Update Telegram bot with this model!")
    print("="*70)


def parse_arguments():
    """Parse CLI arguments"""
    parser = argparse.ArgumentParser(
        description='Train Aggressive Model for Draw Picks',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--input', type=str, default='data/processed/features_real.csv')
    parser.add_argument('--model_name', type=str, default='draw_predictor_aggressive')
    parser.add_argument('--min_prob', type=float, default=0.29, help='Minimum probability (0.29 = 29%%)')
    parser.add_argument('--min_confidence', type=float, default=52, help='Minimum confidence score')
    parser.add_argument('--calibrate', action='store_true', help='Calibrate probabilities')
    
    return parser.parse_args()


def main():
    args = parse_arguments()
    train_and_evaluate_aggressive(args)


if __name__ == "__main__":
    main()