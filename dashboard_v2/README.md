# Dashboard v2

HTML/JS redesign of `dashboard/app.py` (no build step, no Python server logic). Runs locally only: the levelX data may not be shared, so `data/` is gitignored and must never be hosted publicly.

```bash
uv run python dashboard_v2/export.py                 # after each run of Section 10 of the notebook
uv run python -m http.server 8000 -d dashboard_v2    # then open http://localhost:8000
```

- `export.py`: `prediction_outputs/dashboard/` → `data/` (JSON, paths as int16 decimetres, greyscale background).
- `js/store.js`: state and data access · `js/map.js`: canvas map · `js/charts.js`: SVG charts · `js/panels.js`: zone / vehicle cards · `js/pages.js`: time series and accuracy pages · `js/app.js`: navigation and player.
- Keys: space = play / pause, ← → = one second (shift: 10 s), esc = close.
