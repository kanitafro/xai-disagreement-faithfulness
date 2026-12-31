# HELOC data

**Source:** FICO Explainable Machine Learning Challenge (2018), anonymised Home
Equity Line of Credit applications. **Version used:** OpenML ID **45553**
("FICO-HELOC-cleaned"): all 23 features; the rows that are entirely `-9` (no
credit-bureau record) are removed; the special values `-7`, `-8`, `-9` are
encoded as missing. Target: `RiskPerformance`, coded `Bad` = 1.

Not used: OpenML ID 45023, a copy transformed for a tabular benchmark
(10,000 rows, 22 features).

**Access:** `src/real_data.py` downloads it with scikit-learn's `fetch_openml`
and caches it; no file needs to be committed. A local CSV with the same columns
can be passed with `python scripts/run_pilot.py --data heloc --csv path/to/file.csv`.

**Preprocessing (fitted on the training rows of each split only):** median
imputation; a 0/1 missing-indicator column only for features with more than 5%
missing in the training rows. Report the final number of rows and features in
the paper (`summary.json` records both).
