# AGESIM: explainable deep learning for age-based discrimination charges (SAGE-Net)

Code, cached data and reference outputs for the manuscript *Explainable deep learning of age-based
discrimination charges*. The pipeline couples three parts:

* **SAGE-F** (filing): negative-binomial network for state-level age-charge intensity with five feature-group
  encoders, an additive state effect with neighbour imputation, a linear skip path and a deep ensemble.
* **SAGE-R** (redress): neural Dirichlet-multinomial model of the 21 closure actions of 85 charge bases,
  with Aitchison (log-ratio) attribution of the gap between age and other bases.
* **SAGE-X** (explanation engine): exact group-level Shapley values, ensemble and bootstrap uncertainty,
  stability and faithfulness audits, partial dependence and an amplification (calibration-slope) audit.

## Folder layout (extract the zip into `Agesim article`)

```
Agesim article\
  code\               all python files (this folder)
  data\               the five EEOC csv files supplied by the author
  data_external\      cached open data (EEOC state receipts, Census, BLS, BDS) and the state boundary file
  results\            created by the code: figures (600 dpi), tables (csv, xlsx, tex), logs, cache
  results_reference_run\   tables and low-resolution figure previews from the run used in the manuscript
```

The base path is set in `code\config.py` (default
`C:\Users\nfpm5\OneDrive - Northumbria University - Production Azure AD\Desktop\Agesim article`).
Use the environment variable `AGESIM_BASE_DIR` to run from another folder.

## Install and run (Python 3.10 or newer)

```
cd "C:\Users\nfpm5\OneDrive - Northumbria University - Production Azure AD\Desktop\Agesim article\code"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python run_all.py
```

`run_all.py` takes roughly 15 minutes on a laptop CPU (the cross-validation step dominates). Every step can also be
run alone, for example `python run_04_filing_cv.py` (cached jobs are skipped, so an interrupted run resumes).

| file | purpose |
|---|---|
| `config.py`, `utils_io.py`, `plotting.py`, `tables.py` | paths, logging and key-results registry, figure style (panel tags above the panels), table writers |
| `eeoc_state_scraper.py`, `external_data.py`, `spatial.py` | EEOC state pages, Census, BLS and BDS data, boundaries, adjacency, Moran's I, map layout |
| `data_loader.py`, `features.py` | validation and harmonisation of the five csv files, feature groups, lags, folds |
| `sage_f.py`, `sage_r.py`, `baselines.py`, `explain.py`, `evaluation.py` | the two modules, benchmark models, explanation engine, metrics |
| `run_00` to `run_07` | schematic, data audit, state panel and maps, pathway model, cross-validation, explanations, reference benchmarks, compilation |
| `run_08_development_selection.py` | development-era (FY2010 to FY2017) selection of SAGE-F settings; not part of `run_all.py` |

## Outputs

* `results\figures`: Fig01 to Fig19 as 600 dpi png and vector pdf. Multi-panel figures share axes; panel tags are placed
  above the panels and are described only in the captions.
* `results\tables`: Table_01 to Table_22 as csv, xlsx and LaTeX, one workbook `All_tables.xlsx`, and `key_results.json`
  with every number quoted in the manuscript.
* `results\manifest.csv` lists every figure (pixels, dpi) and table.

## Data notes

* The supplied csv files are aggregated (no individual records and no geography). State-level filing data were
  collected from the public EEOC "charge receipts by state" pages; covariates come from open Census Bureau and BLS
  files that need no API key. The cached copies in `data_external` make the run offline; delete a cached file to
  download it again.
* Fiscal year *t* is matched to calendar year *t* for all covariates.
* Random seeds are fixed (`config.SEED`). Deep-learning numbers can differ in the last digits across machines and
  library versions; refresh `key_results.json` and the manuscript tables after a re-run.
