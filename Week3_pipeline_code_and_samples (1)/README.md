# Week 3: beauty & wellness cleaning pipeline
Run order (Python 3, pandas, numpy, scipy, scikit-learn, rapidfuzz, vaderSentiment, matplotlib):
1. `python sim.py`        - creates simulated raw data with known defects in ./raw (seeded, reproducible)
2. `python run.py`        - runs pipeline.py end to end, writes ./cleaned, cleaning_log.csv and metrics.json
3. `python figs3.py`      - rebuilds the report figures from metrics.json
Raw data is simulated (schemas mimic REES46 cosmetics events and Sephora products/reviews). See report Section 4 and 10.
