"""
settle_results.py — rozlicza dziennik zakładów wynikami z all_matches_real.csv
i raportuje ROI per strategia (po podatku 12%).

Użycie:
  python settle_results.py             # rozlicz otwarte wpisy + raport
  python settle_results.py --backfill  # najpierw wciągnij stare picki (legacy_manual25)
"""
import sys

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import argparse
from pathlib import Path
import pandas as pd
import bet_journal


def main():
    ap = argparse.ArgumentParser(description='Rozlicz dziennik zakładów i policz ROI')
    ap.add_argument('--backfill', action='store_true',
                    help='Wciągnij stare results/picks_*.csv jako legacy_manual25')
    args = ap.parse_args()

    if args.backfill:
        bet_journal.backfill_legacy()

    matches_path = Path('data/raw/all_matches_real.csv')
    if not matches_path.exists():
        print(f"❌ Brak {matches_path} — uruchom najpierw download_real_data.py")
        sys.exit(1)

    matches = pd.read_csv(matches_path)
    jour = bet_journal.settle(matches)
    bet_journal.report(jour)


if __name__ == '__main__':
    main()
