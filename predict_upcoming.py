"""
predict_upcoming.py - Draw Prediction Runner
=============================================
Run this before every matchday to get draw predictions.

Usage:
    python predict_upcoming.py                        # Normal use
    python predict_upcoming.py --test                 # Test mode (recent past fixtures)
    python predict_upcoming.py --min_conf 50          # Lower confidence threshold
    python predict_upcoming.py --no_cache             # Force re-download fixtures
    python predict_upcoming.py --model draw_predictor_v2  # Use different model
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import argparse
import sys

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ====================== CONFIG ======================
MODEL_NAME      = 'draw_predictor_v2'
HISTORICAL_DATA = 'data/raw/all_matches_real.csv'
MIN_CONFIDENCE  = 60     # próg z walidacji — nie wiąże, selekcja robi top-N
MIN_PROBABILITY = 0.29   # próg z walidacji — nie wiąże
MIN_ODDS        = 3.0
MAX_ODDS        = 4.0     # zawężone z 4.5: pasmo 4.0-4.5 to szum (+1pp ROI)
TOTAL_PICKS     = 10     # top-10/tydzień (ścieżka C: 5 CORE + 5 PAPER)
CORE_PICKS      = 5      # pozycje 1-5: realna stawka
STAKE_PLN       = 2.0    # płaska stawka na pick CORE; PAPER = 0 (tylko dziennik)
# ====================================================

# Pula selekcji = wszystkie 10 lig (zgodnie z walidacją: +7.9% po podatku).
# NIE filtrujemy lig przed selekcją — tygodniowy top-N sam wybiera najlepsze
# mecze z pełnej puli. Obcinanie do 6 lig zawężało czołówkę i obniżało ROI
# (zmierzone: 6 lig +5.3% vs 10 lig +7.9%). Komentarze per-liga z poprzedniej
# wersji ("Ligue 1 +68%") były dopasowaniem do szumu (n=4-28 picków).
ACTIVE_LEAGUES = [
    'Premier League',
    'La Liga',
    'Bundesliga',
    'Serie A',
    'Ligue 1',
    'Eredivisie',
    'Primeira Liga',
    'Super Lig',
    'Super League',
    'Pro League',
]

# Mapowanie nazw lig: fixture format → historical data format
LEAGUE_NAME_MAP = {
    'La Liga':        'Spain LaLiga',
    'Bundesliga':     'Germany Bundesliga',
    'Serie A':        'Italy SerieA',
    'Ligue 1':        'France Ligue1',
    'Eredivisie':     'Netherlands Eredivisie',
    'Primeira Liga':  'Portugal PrimeiraLiga',
    # Poniższe ligi są w danych treningowych, ale NIE w ACTIVE_LEAGUES
    'Premier League': 'England Premier',
    'Super Lig':      'Turkey SuperLig',
    'Super League':   'Greece SuperLeague',
    'Pro League':     'Belgium ProLeague',
}


def load_dependencies():
    try:
        from models.draw_predictor import DrawPredictor
    except ImportError:
        print("❌ Cannot import DrawPredictor!")
        print("   Make sure you're running from the football-draw-agent folder.")
        sys.exit(1)
    try:
        from create_features_real import FeatureEngineer
    except ImportError:
        print("❌ Cannot import FeatureEngineer!")
        sys.exit(1)
    try:
        from fetch_upcoming_matches import fetch_upcoming_fixtures, clear_cache
    except ImportError:
        print("❌ Cannot import fetch_upcoming_fixtures!")
        sys.exit(1)
    return DrawPredictor, FeatureEngineer, fetch_upcoming_fixtures, clear_cache


def recalculate_elo_from_history(historical_df):
    """
    Przelicz ELO od zera — odtwarzamy pełną historię meczów.
    Nigdy nie ładujemy z pliku (ryzyko nieaktualnych danych).
    """
    from collections import defaultdict

    elo = defaultdict(lambda: 1500)
    k   = 32

    for _, match in historical_df.sort_values('date').iterrows():
        home = match['home_team']
        away = match['away_team']

        home_elo      = elo[home]
        away_elo      = elo[away]
        expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
        expected_away = 1 - expected_home

        if match['home_goals'] > match['away_goals']:
            actual_home, actual_away = 1.0, 0.0
        elif match['home_goals'] == match['away_goals']:
            actual_home, actual_away = 0.5, 0.5
        else:
            actual_home, actual_away = 0.0, 1.0

        elo[home] += k * (actual_home - expected_home)
        elo[away] += k * (actual_away - expected_away)

    print(f"✅ ELO recalculated through {historical_df['date'].max().date()}")
    top = sorted(elo.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"   Top 5: " + ", ".join(f"{t} ({r:.0f})" for t, r in top))

    return elo


def calculate_features_for_upcoming(upcoming_df, historical_df, elo_ratings):
    """
    Oblicz 28 cech modelu dla nadchodzących meczów.
    """
    from create_features_real import FeatureEngineer

    print(f"\n⚙️  Calculating features for {len(upcoming_df)} fixtures...")

    engineer = FeatureEngineer(historical_df, n_matches=5, elo_k=32, load_elo=False)
    for team, rating in elo_ratings.items():
        engineer.elo_ratings[team] = rating

    all_features = []
    skipped      = []

    for _, match in upcoming_df.iterrows():
        home_team  = match['home_team']
        away_team  = match['away_team']
        league_fix = match['league']
        date       = pd.Timestamp(match['date'])
        draw_odds  = match.get('draw_odds', np.nan)

        league_hist = LEAGUE_NAME_MAP.get(league_fix, league_fix)

        if len(historical_df[(historical_df['home_team'] == home_team) |
                              (historical_df['away_team'] == home_team)]) == 0:
            skipped.append(f"{home_team} (no history)")
            continue
        if len(historical_df[(historical_df['home_team'] == away_team) |
                              (historical_df['away_team'] == away_team)]) == 0:
            skipped.append(f"{away_team} (no history)")
            continue

        home_form    = engineer.calculate_team_form_optimized(home_team, date)
        away_form    = engineer.calculate_team_form_optimized(away_team, date)
        h2h          = engineer.calculate_h2h_optimized(home_team, away_team, date)
        league_stats = engineer.calculate_league_stats_optimized(league_hist, date)

        combined_draw_rate = (home_form['draw_rate'] + away_form['draw_rate']) / 2
        goal_diff          = abs(home_form['avg_goals_scored'] - away_form['avg_goals_scored'])
        goal_balance       = 1 - min(goal_diff / 2.0, 1.0)
        def_strength       = 1 - ((home_form['avg_goals_conceded'] + away_form['avg_goals_conceded']) / 4.0)
        def_strength       = max(0, min(def_strength, 1))

        home_elo = engineer.elo_ratings[home_team]
        away_elo = engineer.elo_ratings[away_team]
        elo_diff = home_elo - away_elo

        month           = date.month
        day_of_week     = date.weekday()
        is_weekend      = 1 if day_of_week >= 5 else 0
        home_rest_days  = engineer.calculate_rest_days(home_team, date)
        away_rest_days  = engineer.calculate_rest_days(away_team, date)
        season_progress = engineer.calculate_season_progress(league_hist, date)

        features = {
            'date':      date,
            'home_team': home_team,
            'away_team': away_team,
            'league':    league_fix,
            'draw_odds': draw_odds,

            'home_recent_draws':       home_form['recent_draws'],
            'home_draw_rate':          home_form['draw_rate'],
            'home_avg_goals_scored':   home_form['avg_goals_scored'],
            'home_avg_goals_conceded': home_form['avg_goals_conceded'],
            'home_has_full_history':   home_form['has_full_history'],

            'away_recent_draws':       away_form['recent_draws'],
            'away_draw_rate':          away_form['draw_rate'],
            'away_avg_goals_scored':   away_form['avg_goals_scored'],
            'away_avg_goals_conceded': away_form['avg_goals_conceded'],
            'away_has_full_history':   away_form['has_full_history'],

            'combined_draw_rate':      combined_draw_rate,
            'goal_difference_balance': goal_balance,
            'defensive_strength':      def_strength,

            'h2h_matches':      h2h['h2h_matches'],
            'h2h_draws':        h2h['h2h_draws'],
            'h2h_draw_rate':    h2h['h2h_draw_rate'],
            'h2h_recent_draws': h2h['h2h_recent_draws'],

            'league_draw_rate':        league_stats['league_draw_rate'],
            'league_recent_draw_rate': league_stats['league_recent_draw_rate'],

            'home_elo':       home_elo,
            'away_elo':       away_elo,
            'elo_difference': elo_diff,

            'month':       month,
            'day_of_week': day_of_week,
            'is_weekend':  is_weekend,

            'home_rest_days':  home_rest_days,
            'away_rest_days':  away_rest_days,
            'season_progress': season_progress,
        }

        all_features.append(features)

    if skipped:
        print(f"\n⚠️  Skipped {len(skipped)} matches (teams not in history):")
        for s in skipped:
            print(f"   - {s}")

    if not all_features:
        print("❌ No features could be calculated!")
        return None

    print(f"✅ Features calculated for {len(all_features)} matches")
    return pd.DataFrame(all_features)


def calculate_confidence(row):
    """
    Confidence score — musi być identyczny z train_real_model.py.

    Składniki:
      - Prawdopodobieństwo modelu: 0-50 pkt
      - Edge vs rynek:             0-30 pkt
      - Bliskość ELO:              0-20 pkt
    """
    score = 0
    prob  = row['prob_draw']

    # 1. Prawdopodobieństwo modelu (0-50 pkt)
    score += min(max((prob - 0.25) / 0.25 * 50, 0), 50)

    # 2. Edge vs rynek (0-30 pkt)
    if pd.notna(row.get('draw_odds')) and row.get('draw_odds', 0) > 0:
        edge = prob - (1 / row['draw_odds'])
        if edge > 0:
            score += min(edge / 0.12, 1.0) * 30

    # 3. Bliskość ELO (0-20 pkt)
    elo_diff = abs(row.get('elo_difference', 100))
    score += 20 * np.exp(-0.005 * elo_diff)

    return min(score, 100)


def run_predictions(features_df, predictor):
    print("\n🤖 Running predictions...")
    proba = predictor.predict_draw_probability(features_df)
    df    = features_df.copy()
    df['prob_draw']  = proba
    df['confidence'] = df.apply(calculate_confidence, axis=1)

    mask = df['draw_odds'].notna() & (df['draw_odds'] > 0)
    df['edge'] = np.nan
    df.loc[mask, 'edge'] = df.loc[mask, 'prob_draw'] - (1 / df.loc[mask, 'draw_odds'])

    print(f"✅ {len(df)} predictions generated")
    print(f"   Probability range: {df['prob_draw'].min():.1%} – {df['prob_draw'].max():.1%}")
    print(f"   Confidence range:  {df['confidence'].min():.1f} – {df['confidence'].max():.1f}")
    return df


def validate_feature_schema(predictor, features_df):
    """
    Strażnik schematu — głośny błąd, ZANIM model policzy bzdury.
    Sprawdza: (1) wszystkie cechy modelu obecne, (2) cap rest_days zgodny
    z treningiem (≤14). Klasa błędu rest_days 21→14 raz już uderzyła w ROI —
    tu pada jawnie, zamiast po cichu zatruwać predykcje.
    """
    missing = [f for f in predictor.feature_columns if f not in features_df.columns]
    if missing:
        print(f"\n❌ SCHEMAT CECH: brak {len(missing)} cech modelu: {missing}")
        sys.exit(1)

    for col in ('home_rest_days', 'away_rest_days'):
        if col in features_df.columns and features_df[col].max() > 14:
            print(f"\n❌ SCHEMAT CECH: {col} max={features_df[col].max():.0f} > 14 "
                  f"(cap treningu). Feature engineering rozjechał się z modelem — STOP.")
            sys.exit(1)

    print(f"✓ Schemat cech OK ({len(predictor.feature_columns)} cech, rest_days ≤14)")


def filter_picks(df, min_prob, min_conf, min_odds, max_odds,
                 total_picks=TOTAL_PICKS, core_picks=CORE_PICKS):
    """
    Selekcja zgodna z walidacją (train_real_model.select_top_picks_weekly):
    filtr prob/confidence/okno kursów → grupowanie po tygodniu ISO →
    top-N po confidence w każdym tygodniu.

    Ścieżka C: pozycje 1..{core} = CORE (realna stawka),
    pozycje {core+1}..{total} = PAPER (tylko dziennik, stawka 0).
    Zwraca picki z kolumnami: week, rank_in_week, tier, stake.
    """
    picks = df.copy()

    before = len(picks)
    picks  = picks[picks['prob_draw'] >= min_prob]
    print(f"   After prob filter     (≥{min_prob:.0%}):  {len(picks):3d}  (removed {before - len(picks)})")

    before = len(picks)
    picks  = picks[picks['confidence'] >= min_conf]
    print(f"   After confidence filter (≥{int(min_conf)}):  {len(picks):3d}  (removed {before - len(picks)})")

    # Zwalidowana strategia WYMAGA kursów w oknie — bez kursów nie ma value-betu
    before = len(picks)
    picks  = picks[picks['draw_odds'].notna() &
                   (picks['draw_odds'] >= min_odds) &
                   (picks['draw_odds'] <= max_odds)]
    print(f"   After odds filter  ({min_odds:.1f}–{max_odds:.1f}):  {len(picks):3d}  (removed {before - len(picks)})")

    if len(picks) == 0:
        for c in ['week', 'rank_in_week', 'tier', 'stake']:
            picks[c] = pd.Series(dtype='object')
        return picks

    # Grupowanie po tygodniu ISO + top-N po confidence (jak w walidacji)
    picks['week'] = pd.to_datetime(picks['date']).dt.to_period('W').astype(str)
    selected = []
    for _, g in picks.groupby('week'):
        g = g.sort_values('confidence', ascending=False).head(total_picks).copy()
        g['rank_in_week'] = range(1, len(g) + 1)
        selected.append(g)
    picks = pd.concat(selected, ignore_index=True)

    picks['tier']  = np.where(picks['rank_in_week'] <= core_picks, 'CORE', 'PAPER')
    picks['stake'] = np.where(picks['tier'] == 'CORE', STAKE_PLN, 0.0)
    picks = picks.sort_values(['week', 'rank_in_week']).reset_index(drop=True)

    n_core  = int((picks['tier'] == 'CORE').sum())
    n_paper = int((picks['tier'] == 'PAPER').sum())
    print(f"   Selected: {n_core} CORE (stawka {STAKE_PLN:.0f} PLN) + {n_paper} PAPER (dziennik)")
    return picks


def print_picks(picks, top_n, test_mode=False):
    print("\n" + "="*65)
    if test_mode:
        print("🧪 DRAW PREDICTIONS  [TEST MODE]")
    else:
        print("🎯 DRAW PREDICTIONS")
    print(f"   {datetime.now().strftime('%A, %d %B %Y  %H:%M')}")
    print("="*65)

    if len(picks) == 0:
        print("\n  No picks passed the filters today.")
        return

    def _print_row(row):
        date_str = pd.Timestamp(row['date']).strftime('%a %d %b')
        odds_str = f"{row['draw_odds']:.2f}" if pd.notna(row.get('draw_odds')) else "N/A"
        edge_str = f"{row['edge']*100:+.1f}%" if pd.notna(row.get('edge')) else "N/A"
        print(f"\n  #{int(row['rank_in_week'])}  {row['home_team']} vs {row['away_team']}")
        print(f"       📅 {date_str}  |  🏆 {row['league']}")
        print(f"       🎯 Confidence: {row['confidence']:.0f}/100  |  📊 Prob: {row['prob_draw']:.0%}")
        print(f"       💰 Odds: {odds_str}  |  📈 Edge: {edge_str}  |  💵 Stawka: {row['stake']:.0f} PLN")

    for wk in sorted(picks['week'].unique()):
        wk_picks = picks[picks['week'] == wk]
        core     = wk_picks[wk_picks['tier'] == 'CORE']
        paper    = wk_picks[wk_picks['tier'] == 'PAPER']

        print(f"\n  ══ Tydzień {wk} ══")
        print(f"\n  ✅ CORE — OBSTAW ({len(core)} × {STAKE_PLN:.0f} PLN):")
        for _, row in core.iterrows():
            _print_row(row)

        if len(paper) > 0:
            print(f"\n  📒 PAPER — TYLKO DZIENNIK, nie obstawiaj ({len(paper)}):")
            for _, row in paper.iterrows():
                _print_row(row)

    print("\n" + "="*65)


def save_picks(picks, top_n, test_mode=False):
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)

    ts     = datetime.now().strftime('%Y%m%d_%H%M')
    prefix = 'test_' if test_mode else ''

    csv_path = results_dir / f'{prefix}picks_{ts}.csv'
    all_path = results_dir / f'{prefix}all_predictions_{ts}.csv'
    txt_path = results_dir / f'{prefix}picks_{ts}.txt'

    # CSV gotowy do dziennika zakładów (Faza 2 — bet_journal.csv)
    journal_cols = ['date', 'week', 'league', 'home_team', 'away_team',
                    'draw_odds', 'prob_draw', 'confidence', 'edge',
                    'rank_in_week', 'tier', 'stake']
    picks[[c for c in journal_cols if c in picks.columns]].to_csv(csv_path, index=False)
    picks.to_csv(all_path, index=False)

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("DRAW PREDICTIONS\n")
        f.write(f"Generated: {datetime.now().strftime('%A, %d %B %Y at %H:%M')}\n")
        if test_mode:
            f.write("MODE: TEST (past fixtures)\n")
        f.write("="*50 + "\n\n")

        for _, row in picks.iterrows():
            odds_str = f"{row['draw_odds']:.2f}" if pd.notna(row.get('draw_odds')) else "N/A"
            edge_str = f"{row['edge']*100:+.1f}%" if pd.notna(row.get('edge')) else "N/A"
            f.write(f"[{row['tier']}] #{int(row['rank_in_week'])}  "
                    f"{row['home_team']} vs {row['away_team']}\n")
            f.write(f"    Date:        {pd.Timestamp(row['date']).strftime('%a %d %b')}\n")
            f.write(f"    League:      {row['league']}\n")
            f.write(f"    Confidence:  {row['confidence']:.0f}/100\n")
            f.write(f"    Probability: {row['prob_draw']:.0%}\n")
            f.write(f"    Odds:        {odds_str}\n")
            f.write(f"    Edge:        {edge_str}\n")
            f.write(f"    Stake:       {row['stake']:.0f} PLN ({row['tier']})\n\n")

    print(f"\n💾 Picks saved to:")
    print(f"   {txt_path}")
    print(f"   {csv_path}")
    print(f"📊 All predictions: {all_path}")


def main():
    parser = argparse.ArgumentParser(description='Draw Prediction Runner v3')
    parser.add_argument('--test',     action='store_true',   help='Use recent past fixtures for testing')
    parser.add_argument('--min_conf', type=int,   default=MIN_CONFIDENCE)
    parser.add_argument('--min_prob', type=float, default=MIN_PROBABILITY)
    parser.add_argument('--min_odds', type=float, default=MIN_ODDS)
    parser.add_argument('--max_odds', type=float, default=MAX_ODDS)
    parser.add_argument('--top_n',    type=int,   default=TOTAL_PICKS)
    parser.add_argument('--no_cache', action='store_true')
    parser.add_argument('--model',    type=str,   default=MODEL_NAME)
    args = parser.parse_args()

    model_name = args.model

    print("\n" + "="*65)
    print("⚽ DRAW PREDICTION SYSTEM v3")
    print("="*65)
    print(f"\n⚙️  Settings:")
    print(f"   Model:           {model_name}")
    print(f"   League pool:     {len(ACTIVE_LEAGUES)} (pełna pula — selekcja: top-{TOTAL_PICKS}/tydz., {CORE_PICKS} CORE)")
    print(f"   Min confidence:  {args.min_conf}/100")
    print(f"   Min probability: {args.min_prob:.0%}")
    print(f"   Odds range:      {args.min_odds:.1f} – {args.max_odds:.1f}")
    print(f"   Top picks:       {args.top_n}")
    if args.test:
        print(f"   Mode:            🧪 TEST")

    DrawPredictor, FeatureEngineer, fetch_upcoming_fixtures, clear_cache = load_dependencies()

    # ── STEP 1: Load model ──────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"STEP 1: Loading model '{model_name}'")
    print(f"{'─'*65}")
    predictor = DrawPredictor()
    try:
        predictor.load_model(model_name)
    except FileNotFoundError:
        print(f"\n❌ Model '{model_name}' not found!")
        print(f"   Run: python train_real_model.py")
        sys.exit(1)

    # ── STEP 2: Fetch fixtures ──────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"STEP 2: Fetching fixtures")
    print(f"{'─'*65}")
    if args.no_cache:
        clear_cache()

    fixtures = fetch_upcoming_fixtures(
        days_ahead=14,
        use_cache=not args.no_cache,
        test_mode=args.test
    )

    if fixtures is None or len(fixtures) == 0:
        print("\n❌ No fixtures available.")
        sys.exit(1)

    # ── Filtruj do aktywnych lig ────────────────────────────────────────
    before   = len(fixtures)
    fixtures = fixtures[fixtures['league'].isin(ACTIVE_LEAGUES)].copy()
    print(f"\n🏆 League filter: {before} → {len(fixtures)} fixtures")
    print(f"   Keeping: {', '.join(sorted(fixtures['league'].unique()))}")

    if len(fixtures) == 0:
        print("\n❌ No fixtures in active leagues.")
        sys.exit(1)

    # ── STEP 3: Load historical data ────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"STEP 3: Loading historical data")
    print(f"{'─'*65}")
    historical_path = Path(HISTORICAL_DATA)
    if not historical_path.exists():
        print(f"\n❌ Historical data not found: {historical_path}")
        print(f"   Run: python download_real_data.py")
        sys.exit(1)

    historical_df = pd.read_csv(historical_path)
    historical_df['date'] = pd.to_datetime(historical_df['date'])
    print(f"✅ Loaded {len(historical_df):,} historical matches")
    print(f"   Range: {historical_df['date'].min().date()} → {historical_df['date'].max().date()}")

    # ── STEP 4: Recalculate ELO ─────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"STEP 4: Recalculating ELO ratings")
    print(f"{'─'*65}")
    print(f"   Replaying {len(historical_df):,} matches...")
    elo_ratings = recalculate_elo_from_history(historical_df)

    # ── STEP 5: Calculate features ──────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"STEP 5: Calculating features (28 model features)")
    print(f"{'─'*65}")
    features_df = calculate_features_for_upcoming(fixtures, historical_df, elo_ratings)
    if features_df is None:
        sys.exit(1)

    validate_feature_schema(predictor, features_df)

    # ── STEP 6: Run predictions ─────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"STEP 6: Running predictions")
    print(f"{'─'*65}")
    predictions_df = run_predictions(features_df, predictor)

    # ── STEP 7: Filter picks ────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"STEP 7: Filtering picks")
    print(f"{'─'*65}")
    print(f"   Starting with {len(predictions_df)} matches:")
    picks = filter_picks(
        predictions_df,
        min_prob=args.min_prob,
        min_conf=args.min_conf,
        min_odds=args.min_odds,
        max_odds=args.max_odds
    )

    # ── Output ──────────────────────────────────────────────────────────
    print_picks(picks, args.top_n, test_mode=args.test)

    if len(picks) > 0:
        save_picks(picks, args.top_n, test_mode=args.test)
        if not args.test:
            import bet_journal
            bet_journal.append_picks(picks, strategy='validated_C')

    print("\n✅ Done!")
    input("\nPress ENTER to exit...")


if __name__ == "__main__":
    main()