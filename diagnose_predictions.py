"""
diagnose_predictions.py
========================
Run this to see WHY the model predicted 40-54% draw probability
for every single match on matchday 1.

Usage: python diagnose_predictions.py
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def main():
    print("\n" + "="*70)
    print("🔍 PREDICTION DIAGNOSIS — Why did 49/60 matches pass filters?")
    print("="*70)

    # ── Load training features ──────────────────────────────────────
    features_path = Path('data/processed/features_real.csv')
    if not features_path.exists():
        print(f"❌ Cannot find {features_path}")
        print("   Run create_features_real.py first")
        return

    train_df = pd.read_csv(features_path)
    print(f"\n📂 Training data: {len(train_df):,} matches")

    # ── Load live predictions ───────────────────────────────────────
    results_dir = Path('results')
    pred_files = sorted(results_dir.glob('all_predictions_*.csv'))
    if not pred_files:
        print("❌ No prediction files found in results/")
        return

    live_df = pd.read_csv(pred_files[-1])  # Latest one
    print(f"📂 Live predictions: {len(live_df)} matches from {pred_files[-1].name}")

    # ── Compare key features ────────────────────────────────────────
    features_to_compare = [
        'home_rest_days', 'away_rest_days', 'season_progress',
        'home_draw_rate', 'away_draw_rate', 'combined_draw_rate',
        'elo_difference', 'defensive_strength', 'goal_difference_balance',
        'h2h_draw_rate', 'league_draw_rate', 'league_recent_draw_rate',
        'home_avg_goals_scored', 'away_avg_goals_scored',
    ]

    print(f"\n{'Feature':30s} {'Train mean':>12s} {'Live mean':>12s} {'Diff':>10s} {'PROBLEM?':>10s}")
    print("-" * 80)

    problems = []
    for f in features_to_compare:
        if f in train_df.columns and f in live_df.columns:
            t_mean = train_df[f].mean()
            l_mean = live_df[f].mean()
            t_std  = train_df[f].std()

            # How many standard deviations away from training mean?
            if t_std > 0:
                z_score = abs(l_mean - t_mean) / t_std
            else:
                z_score = 0

            flag = ""
            if z_score > 3:
                flag = "🔴 EXTREME"
                problems.append((f, t_mean, l_mean, z_score))
            elif z_score > 2:
                flag = "🟡 HIGH"
                problems.append((f, t_mean, l_mean, z_score))
            elif z_score > 1:
                flag = "🟠 MILD"

            print(f"  {f:30s} {t_mean:10.3f}   {l_mean:10.3f}   {z_score:8.1f}σ   {flag}")

    # ── Rest days deep dive ─────────────────────────────────────────
    print(f"\n{'='*70}")
    print("📊 REST DAYS — Deep Dive")
    print(f"{'='*70}")

    print(f"\n  Training data distribution (home_rest_days):")
    rest_bins = [0, 3, 5, 7, 10, 14, 21, 100]
    rest_labels = ['0-3', '4-5', '6-7', '8-10', '11-14', '15-21', '21+']
    train_rest = pd.cut(train_df['home_rest_days'], bins=rest_bins, labels=rest_labels)
    for label in rest_labels:
        count = (train_rest == label).sum()
        pct = count / len(train_df) * 100
        draw_rate = train_df[train_rest == label]['is_draw'].mean() if count > 0 else 0
        bar = '█' * int(pct)
        print(f"    {label:6s}: {count:6d} ({pct:5.1f}%)  draw rate: {draw_rate:.1%}  {bar}")

    print(f"\n  Live predictions distribution (home_rest_days):")
    print(f"    ALL matches have rest_days = {live_df['home_rest_days'].min():.0f}-{live_df['home_rest_days'].max():.0f}")
    print(f"    This is because of the international break!")

    # ── Check: what does the model think about high rest days? ──────
    print(f"\n  Training matches with rest_days ≥ 18:")
    high_rest = train_df[train_df['home_rest_days'] >= 18]
    if len(high_rest) > 0:
        print(f"    Found {len(high_rest)} matches ({len(high_rest)/len(train_df)*100:.1f}%)")
        print(f"    Draw rate in high-rest matches: {high_rest['is_draw'].mean():.1%}")
        print(f"    Draw rate in normal-rest matches: {train_df[train_df['home_rest_days'] < 18]['is_draw'].mean():.1%}")
    else:
        print(f"    Found 0 matches — model has NEVER seen this!")

    # ── Probability distribution comparison ─────────────────────────
    print(f"\n{'='*70}")
    print("📊 PROBABILITY DISTRIBUTION")
    print(f"{'='*70}")

    print(f"\n  Live prediction probabilities:")
    print(f"    Min:  {live_df['prob_draw'].min():.1%}")
    print(f"    Mean: {live_df['prob_draw'].mean():.1%}")
    print(f"    Max:  {live_df['prob_draw'].max():.1%}")
    print(f"    Std:  {live_df['prob_draw'].std():.1%}")
    print(f"    All above 29%: {(live_df['prob_draw'] >= 0.29).sum()}/{len(live_df)}")
    print(f"    All above 40%: {(live_df['prob_draw'] >= 0.40).sum()}/{len(live_df)}")

    # ── Confidence distribution ─────────────────────────────────────
    print(f"\n  Confidence distribution:")
    for thresh in [60, 70, 80, 90, 95]:
        count = (live_df['confidence'] >= thresh).sum()
        print(f"    ≥{thresh}: {count}/{len(live_df)} ({count/len(live_df)*100:.0f}%)")

    # ── Summary & recommendations ───────────────────────────────────
    print(f"\n{'='*70}")
    print("💡 DIAGNOSIS SUMMARY")
    print(f"{'='*70}")

    if problems:
        print(f"\n  Found {len(problems)} features with unusual distributions:")
        for f, t_mean, l_mean, z in problems:
            print(f"    🔴 {f}: training mean={t_mean:.2f}, live={l_mean:.2f} ({z:.1f}σ away)")

    print(f"""
  ROOT CAUSE:
  After the international break, ALL teams had 20-21 days rest.
  During training, rest days were typically 5-8 days.
  The model interprets extreme rest as a strong draw signal,
  pushing every match to 40-54% draw probability.

  Additionally, season_progress=0.889 (April) may be slightly
  over-represented or under-represented in training data.

  RECOMMENDED FIXES:
  1. Cap rest_days at 14 in both training AND prediction
     (anything above 14 is an international break, not meaningful)
  2. Consider removing rest_days entirely if it adds more noise
     than signal
  3. After fixing, retrain the model and re-validate
  4. Tighten filters or use a top-N selection instead of thresholds
""")


if __name__ == "__main__":
    main()