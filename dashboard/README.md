# Dashboard

Shows the results of the prediction notebook: map with predicted paths, traffic variables over time, accuracy and insights. Plain HTML/JS, no build step. Runs locally only: the levelX data may not be shared, so `data/` is gitignored and must not be hosted publicly.

```bash
uv run python dashboard/export.py                 # after each run of Section 10 of the notebook
uv run python -m http.server 8000 --bind 127.0.0.1 -d dashboard    # then open http://localhost:8000
```

- `export.py`: `prediction_outputs/dashboard/` → `data/` (JSON, paths as int16 decimetres, greyscale background).
- `js/store.js`: state and data access · `js/map.js`: canvas map · `js/charts.js`: SVG charts · `js/panels.js`: zone / vehicle cards · `js/pages.js`: time series and accuracy pages · `js/insights.js`: insights page · `js/app.js`: navigation and player.
- Keys: space = play / pause, ← → = one second (shift: 10 s), esc = close.
