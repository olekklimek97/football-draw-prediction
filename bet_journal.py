"""
bet_journal.py — trwały rejestr zakładów (CORE realny + PAPER "na sucho").

Jedno źródło prawdy: każdy pick zapisany raz (dedup po bet_id), rozliczany po fakcie.
ROI liczymy przez pnl_unit = zysk na 1 jednostkę stawki po podatku 12%, dzięki czemu
PAPER (stake=0) też ma sensowny wynik do oceny — to metryka sukcesu Fazy 3 (xG):
pozycje 6-10 (PAPER) mają z czasem przestać być ujemne.

Kolumny:
  bet_id        klucz: match_date|home|away|tier|strategy (dedup)
  generated_at  kiedy pick powstał
  strategy      validated_C (nowe) | legacy_manual25 (stare, era "pokaż 25")
  match_date, week, league, home_team, away_team
  draw_odds, prob_draw, confidence, edge, rank_in_week, tier
  stake         realna stawka PLN (CORE>0, PAPER=0, LEGACY=NaN=nieznana)
  result        DRAW | NO_DRAW | '' (otwarte)
  pnl           realny wynik PLN (stake * pnl_unit); NaN gdy stake nieznana
  pnl_unit      wynik na 1 jednostkę po podatku (odds*(1-TAX)-1 lub -1)
  settled_at    kiedy rozliczono
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

JOURNAL_PATH = Path('data/bet_journal.csv')
TAX = 0.12

COLS = [
    'bet_id', 'generated_at', 'strategy', 'match_date', 'week', 'league',
    'home_team', 'away_team', 'draw_odds', 'prob_draw', 'confidence', 'edge',
    'rank_in_week', 'tier', 'stake', 'result', 'pnl', 'pnl_unit', 'settled_at',
]


def _bet_id(match_date, home, away, tier, strategy):
    return f"{match_date}|{home}|{away}|{tier}|{strategy}"


_TEXT_COLS = ['bet_id', 'generated_at', 'strategy', 'match_date', 'week',
              'league', 'home_team', 'away_team', 'tier', 'result', 'settled_at']


def load():
    if JOURNAL_PATH.exists():
        df = pd.read_csv(JOURNAL_PATH)
    else:
        df = pd.DataFrame(columns=COLS)
    # Puste komórki tekstowe wracają z CSV jako NaN(float) — w pandas 3.0 nie da
    # się wtedy wpisać stringa. Trzymamy kolumny tekstowe jako object z '' zamiast NaN.
    for c in _TEXT_COLS:
        if c in df.columns:
            df[c] = df[c].astype('object').where(df[c].notna(), '')
    return df


def save(df):
    JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    for c in COLS:
        if c not in df.columns:
            df[c] = np.nan
    df[COLS].to_csv(JOURNAL_PATH, index=False)


def _append_rows(rows):
    """Dopisz listę dictów; dedup po bet_id (pierwszy wygrywa)."""
    if not rows:
        return load()
    new  = pd.DataFrame(rows)
    jour = load()
    combined = pd.concat([jour, new], ignore_index=True)
    combined = combined.drop_duplicates(subset='bet_id', keep='first')
    save(combined)
    added = len(combined) - len(jour)
    print(f"📒 Dziennik: +{added} nowych ({len(new) - added} duplikatów pominięto) "
          f"→ {len(combined)} wpisów łącznie")
    return combined


def append_picks(picks, strategy, generated_at=None):
    """Dopisz picki z predict_upcoming (kolumny tier/stake/rank_in_week/week)."""
    if picks is None or len(picks) == 0:
        return load()
    gen  = generated_at or datetime.now().isoformat(timespec='seconds')
    rows = []
    for _, r in picks.iterrows():
        md   = pd.Timestamp(r['date']).date().isoformat()
        tier = str(r.get('tier', ''))
        rows.append({
            'bet_id':       _bet_id(md, r['home_team'], r['away_team'], tier, strategy),
            'generated_at': gen,
            'strategy':     strategy,
            'match_date':   md,
            'week':         r.get('week', ''),
            'league':       r.get('league', ''),
            'home_team':    r['home_team'],
            'away_team':    r['away_team'],
            'draw_odds':    r.get('draw_odds', np.nan),
            'prob_draw':    r.get('prob_draw', np.nan),
            'confidence':   r.get('confidence', np.nan),
            'edge':         r.get('edge', np.nan),
            'rank_in_week': r.get('rank_in_week', np.nan),
            'tier':         tier,
            'stake':        r.get('stake', np.nan),
            'result':       '',
            'pnl':          np.nan,
            'pnl_unit':     np.nan,
            'settled_at':   '',
        })
    return _append_rows(rows)


def backfill_legacy(results_dir=Path('results'), pattern='picks_2026*.csv'):
    """
    Jednorazowo wciągnij stare picki (era "pokaż 25, wybierz ręcznie") jako
    strategy=legacy_manual25, tier=LEGACY. Stawka NIEZNANA (nie wiemy które
    realnie obstawiono) → stake/pnl = NaN; liczymy tylko pnl_unit (jakość
    rekomendacji per jednostka). Idempotentne — dedup po bet_id.
    """
    files = sorted(Path(results_dir).glob(pattern))
    rows  = []
    for f in files:
        d = pd.read_csv(f)
        if not {'date', 'home_team', 'away_team', 'draw_odds'}.issubset(d.columns):
            continue
        d = d.reset_index(drop=True)
        for i, r in d.iterrows():
            md = pd.Timestamp(r['date']).date().isoformat()
            wk = str(pd.Timestamp(r['date']).to_period('W'))
            rows.append({
                'bet_id':       _bet_id(md, r['home_team'], r['away_team'], 'LEGACY', 'legacy_manual25'),
                'generated_at': datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec='seconds'),
                'strategy':     'legacy_manual25',
                'match_date':   md,
                'week':         wk,
                'league':       r.get('league', ''),
                'home_team':    r['home_team'],
                'away_team':    r['away_team'],
                'draw_odds':    r.get('draw_odds', np.nan),
                'prob_draw':    r.get('prob_draw', np.nan),
                'confidence':   r.get('confidence', np.nan),
                'edge':         r.get('edge', np.nan),
                'rank_in_week': i + 1,
                'tier':         'LEGACY',
                'stake':        np.nan,   # nieznana — nie wiemy które obstawiono
                'result':       '',
                'pnl':          np.nan,
                'pnl_unit':     np.nan,
                'settled_at':   '',
            })
    print(f"📥 Backfill: {len(files)} plików, {len(rows)} picków do wciągnięcia")
    return _append_rows(rows)


def settle(matches_df):
    """Domknij niezrozliczone wpisy, których wynik jest już w matches_df."""
    jour = load()
    if len(jour) == 0:
        print("Dziennik pusty — nic do rozliczenia.")
        return jour

    m = matches_df.copy()
    m['match_date'] = pd.to_datetime(m['date']).dt.date.astype(str)
    m['key'] = m['match_date'] + '|' + m['home_team'] + '|' + m['away_team']
    result_map = m.drop_duplicates('key').set_index('key')['is_draw'].to_dict()

    settled_now = 0
    for i, row in jour.iterrows():
        if str(row.get('result', '')) in ('DRAW', 'NO_DRAW'):
            continue
        key = f"{row['match_date']}|{row['home_team']}|{row['away_team']}"
        if key not in result_map:
            continue
        is_draw = int(result_map[key])
        odds    = float(row['draw_odds']) if pd.notna(row['draw_odds']) else 0.0
        unit    = (odds * (1 - TAX) - 1) if is_draw else -1.0
        stake   = float(row['stake']) if pd.notna(row['stake']) else np.nan
        jour.at[i, 'result']     = 'DRAW' if is_draw else 'NO_DRAW'
        jour.at[i, 'pnl_unit']   = unit
        jour.at[i, 'pnl']        = stake * unit if pd.notna(stake) else np.nan
        jour.at[i, 'settled_at'] = datetime.now().isoformat(timespec='seconds')
        settled_now += 1

    save(jour)
    print(f"✓ Rozliczono {settled_now} nowych wpisów")
    return jour


def report(jour=None):
    if jour is None:
        jour = load()
    s = jour[jour['result'].isin(['DRAW', 'NO_DRAW'])].copy()
    print("\n" + "=" * 60)
    print("📒 DZIENNIK — PODSUMOWANIE")
    print("=" * 60)
    print(f"  Wpisów łącznie:   {len(jour)}")
    print(f"  Rozliczonych:     {len(s)}")
    print(f"  Otwartych:        {len(jour) - len(s)}")
    if len(s) == 0:
        return

    for strat, g in s.groupby('strategy'):
        hit      = (g['result'] == 'DRAW').mean()
        roi_unit = g['pnl_unit'].mean() * 100
        print(f"\n  [{strat}] {len(g)} rozliczonych | trafność {hit:.1%} | ROI/jedn. {roi_unit:+.1f}%")
        real = g[g['stake'].fillna(0) > 0]
        if len(real) > 0:
            print(f"      realne: postawione {real['stake'].sum():.0f} PLN | "
                  f"P&L {real['pnl'].sum():+.1f} PLN")
        if g['tier'].nunique() > 1:
            for tier, gt in g.groupby('tier'):
                print(f"      {tier:6s}: {len(gt):3d} | trafność {(gt['result']=='DRAW').mean():.1%} | "
                      f"ROI/jedn. {gt['pnl_unit'].mean()*100:+.1f}%")
