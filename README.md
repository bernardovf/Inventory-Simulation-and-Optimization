# Inventory simulation and optimization

## Quick start

```bash
pip install -r requirements.txt
python -m forecasting.run_validation   # forecast models: train 2021, validate 2022
python -m forecasting.safety_stock     # safety stock + reorder points (edit data/lead_times.csv first)
python -m pytest -q tests
```

Run from the repository root. The scripts also work as plain files
(`python forecasting/safety_stock.py`) from any folder. Outputs go to
`results/forecasting/`; see its `REPORT.md`.
