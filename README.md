# Football Draw Prediction

ML system for predicting football draws across 10 European leagues. Built as a portfolio project with real-world value betting application (Polish market, 12% betting tax).

## Overview

The system trains a gradient boosting classifier on ~21,000 historical matches to predict draws — one of the hardest outcomes to forecast in football. Draws are inherently noisy (~26% baseline across all matches), so the goal isn't perfect prediction, but identifying matches where the model's draw probability exceeds what bookmaker odds imply, creating positive expected value (+EV) bets.

**Validation results:** 37.0% accuracy on 284 picks (top-5 per week, odds 3.0–4.0), **+8.9% ROI after 12% Polish betting tax**. Exact numbers and the frozen data snapshot (sha256) live in [`data/frozen/MANIFEST.md`](data/frozen/MANIFEST.md) for reproducibility.

**Live results (legacy strategy, settled):** 49 recommended picks across 5 matchdays, 28.6% accuracy, **−15.4% ROI per unit after tax**. These came from the earlier "show 25, pick manually" approach — *not* the validated top-5 strategy that live now emits. Per-matchday swings were large (−100% to +63%). Live performance is now tracked in a settled bet journal (`bet_journal.csv`) that separates real CORE stakes from paper-traded picks 6–10.

## How It Works

1. **`download_real_data.py`** — Pulls historical match results from football-data.co.uk for 10 leagues × 7 seasons (2019/20 through 2025/26). Auto-refreshes the current season file when older than 3 days, caches completed seasons permanently.

2. **`create_features_real.py`** — Engineers 28 features per match:
   - Team form (recent draws, draw rate, avg goals scored/conceded)
   - Head-to-head history
   - League-level draw rates
   - ELO ratings (recalculated by replaying full match history)
   - Rest days and season progress

3. **`train_real_model.py`** — Trains a GradientBoostingClassifier on all 10 leagues with chronological train/val/test split. Validates with a weekly picks simulation that mirrors live betting conditions.

4. **`fetch_upcoming_matches.py`** — Fetches upcoming fixtures with odds. Triple-source cascade:
   - **Primary:** The Odds API (requires free API key)
   - **Fallback:** football-data.co.uk fixtures.csv
   - **Last resort:** manual CSV file (`data/raw/upcoming_fixtures_manual.csv`)

5. **`predict_upcoming.py`** — Runs predictions on upcoming fixtures, then applies the validated strategy: weekly top-10 by confidence within odds 3.0–4.0, split into **5 CORE** picks (real stake) and **5 PAPER** picks (tracked, not bet). A feature-schema guard fails loudly if features drift from the trained model.

6. **`settle_results.py`** — After matches finish, settles the bet journal (`bet_journal.csv`) against actual results and reports ROI per strategy and tier (CORE vs PAPER), after 12% tax.

## Key Design Decisions

- **Train on all 10 leagues, *select* (not pre-filter) at prediction time.** Excluding weak leagues from training reduced accuracy by ~15% in early experiments. Pre-filtering leagues *before* selection also hurt ROI (measured: 6 leagues +5.3% vs all 10 +7.9% after tax) by narrowing the weekly shortlist.

- **Selection pool: all 10 leagues.** The weekly top-N picks the best matches from the full pool; the model rarely surfaces weak-league games, and at the top-N level they don't drag ROI. Earlier per-league exclusions ("Ligue 1 +68%") were overfitting to 4–28-pick samples.

- **Bookmaker odds are NOT a model feature.** Using `odds_implied_draw_prob` as input introduces market bias. Odds are used only post-prediction for the confidence/edge calculation.

- **ELO ratings recalculated fresh every run.** Loading a saved ELO file risks using stale values. Replaying full history takes ~10 seconds and is always current.

- **No isotonic calibration.** Tested — destroyed ROI on this dataset size. May revisit at 100K+ matches.

## Quickstart

Requirements: Python 3.8+, pandas, numpy, scikit-learn, requests.

```bash
# 0. Install dependencies (pinned versions)
pip install -r requirements.txt

# 1. Download historical data (~17 MB across 70 CSV files)
python download_real_data.py

# 2. Engineer features (takes ~10 minutes for 21K matches)
python create_features_real.py

# 3. Train model
python train_real_model.py

# 4. Fetch upcoming fixtures and run predictions
python fetch_upcoming_matches.py
python predict_upcoming.py

# 5. After matches finish: settle the bet journal and print ROI
python settle_results.py
```

Optional: Create `config.json` with The Odds API key for primary fixture source:
```json
{"odds_api_key": "YOUR_KEY_HERE"}
```

## Project Structure

```
football-draw-agent/
├── requirements.txt            # Pinned dependency versions
├── download_real_data.py       # Step 1: pull historical data
├── create_features_real.py     # Step 2: engineer 28 features
├── train_real_model.py         # Step 3: train + validate
├── fetch_upcoming_matches.py   # Step 4: fetch fixtures
├── predict_upcoming.py         # Step 5: predict + select CORE/PAPER picks
├── settle_results.py           # Step 6: settle bet journal + ROI report
├── bet_journal.py              # Bet journal: append, settle, report
├── models/
│   └── draw_predictor.py       # Model wrapper class
├── data/                       # Generated by pipeline (gitignored)
│   ├── raw/historical/         # CSV files per league/season
│   ├── processed/              # Engineered features + ELO ratings
│   ├── frozen/                 # Immutable validation snapshot + MANIFEST
│   ├── cache/                  # Fixture cache
│   └── bet_journal.csv         # Settled bet log (local)
└── results/                    # Predictions + validation stats (gitignored)
```

## Known Limitations

- **Confidence scores are compressed.** Most picks score 90-100, so picks #1 and #25 are essentially indistinguishable. This was the biggest source of variance in live testing — top 5 picks performed similarly to top 25, suggesting the ranking signal is weak.

- **Validation ROI ≠ live ROI.** The 9.7% validation figure assumes flat 1-unit stakes and average odds; real bookmaker odds and Polish 12% tax shrink the margin.

- **Sample size is small for live results.** 35 bets is well below the ~100+ needed to distinguish skill from variance. Trends look promising but inconclusive.

- **No xG features.** Adding rolling xG from fbref.com or understat.com is a planned improvement.

## Disclaimer

This is an educational portfolio project. Sports betting carries significant risk and most participants lose money long-term. Never bet more than you can afford to lose. The validation and live results documented here are not a guarantee of future performance, and even profitable expected value strategies experience extended losing streaks. If gambling becomes a problem, seek help.

## License

MIT — feel free to learn from, fork, or build on top of this work.
