# Zamrożony snapshot walidacji — 2026-06-15

Nienaruszalna podstawa do mierzenia każdej zmiany modelu (Faza 3 / xG).
NIE nadpisywać. Każdy retrain mierzymy względem TEGO pliku i TEGO podziału.

## Plik
- nazwa: features_real_20260615.csv
- sha256: 1649c299602c12c1f0dd2efff3dbe3929bb5f8768d05a9aecfb645fbb12436cc
- wiersze: 21,071
- zakres dat: 2019-08-09 → 2026-05-04
- ligi: 10 (Belgium ProLeague, England Premier, France Ligue1, Germany Bundesliga, Greece SuperLeague, Italy SerieA, Netherlands Eredivisie, Portugal PrimeiraLiga, Spain LaLiga, Turkey SuperLig)
- draw rate: 0.2624

## Podział czasowy 60/20/20 (jak w train_real_model.py)
- train: wiersze 0..12,642  (2019-08-09 → 2023-09-18)
- val:   wiersze 12,642..16,856  (2023-09-18 → 2025-01-19)
- test:  wiersze 16,856..21,071  (2025-01-19 → 2026-05-04)

## Zmierzona baza — STRATEGIA LIVE (model 2026-05-08, top-5/tydzień, okno 3.0-4.0)
- 284 picków | 37.0% trafień | ROI pre-tax +23.8% | ROI po podatku +8.9%
- To jest baseline ścieżki CORE. Live (predict_upcoming.py) emituje tę samą strategię,
  rozszerzoną o 5 picków PAPER (pozycje 6-10, stawka 0) do dziennika.
- Dla referencji: to samo przy oknie 3.0-4.5 dawało 284 picki, 36.6%, tax +7.9%.
