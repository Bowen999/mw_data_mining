# Metabolomics Workbench Pipeline

End-to-end pipeline for downloading, enriching, classifying, and peak-picking studies from the [Metabolomics Workbench](https://www.metabolomicsworkbench.org) repository.

---

## Project Structure

```
metabolomics_workbench/
├── scripts/
│   ├── download_all.py            # Step 1 — scrape & normalize all 4,000+ studies
│   ├── enrich_and_classify.py     # Step 2 — detail scraping + LLM classification (CLI)
│   ├── peak_picking_pipeline.py   # Step 3 — download raw data & run peak picking
│   ├── peak_picking.py            # Core peak picking logic (pyopenms)
│   ├── llm_classify_legacy.py     # (legacy) standalone LLM classifier
│   └── detail_enricher_legacy.py  # (legacy) standalone detail enricher
├── data/
│   └── metabolomics_workbench_all_studies.csv   # Master study list (output of Step 1)
├── results/
│   ├── studies_enriched.csv       # Enriched + classified studies (output of Step 2)
│   ├── human_wm_lipid.csv         # Example filtered subset (Homo sapiens, lipid)
│   ├── human_wm_lipid_classified.csv
│   ├── peaks/
│   │   └── {STUDY_ID}/            # Per-study peak picking output
│   │       ├── factors.csv        # Study design (sample metadata)
│   │       └── peaks/
│   │           └── {sample}.csv   # Peak features per raw file
│   └── plots/
│       ├── dist_analysis.png
│       ├── dist_species.png
│       └── dist_raw_data_types.png
├── pipeline_test.ipynb            # Interactive test notebook (filter → sample → peak pick)
└── README.md
```

---

## Step 1 — Download & Normalize All Studies

**Script:** `scripts/download_all.py`

Scrapes all studies from the Metabolomics Workbench listing page using POST-based pagination, normalizes key categorical columns, and produces distribution plots.

```bash
python scripts/download_all.py
```

**Output:** `data/metabolomics_workbench_all_studies.csv`

**Columns produced:**

| Column | Description |
|---|---|
| Study ID | MW study identifier (e.g. `ST001689`) |
| Study Title | Full title |
| Species | Raw species string from the site |
| Institute | Submitting institution |
| Analysis | Raw analysis type |
| Released | Release date |
| Version | Version number |
| Samples | Sample count |
| Raw Data Types | Raw format string (e.g. `mzML, raw(Thermo)`) |
| Data Size | Total archive size (e.g. `7.3G`) |
| Analysis_normalized | Normalized analysis method (`LC-MS`, `GC-MS`, `NMR`, …) |
| Species_normalized | Normalized species name (`Homo sapiens`, `Mus musculus`, …) |
| Raw_Data_Types_normalized | Normalized format(s) joined with `;` (e.g. `mzML; Thermo RAW`) |
| Data_Size_MB | Total size in MB (numeric) |
| Data_Size_Per_Sample_MB | Size per sample in MB = `Data_Size_MB / Samples` |

**Plots saved to** `results/plots/`:
- `dist_analysis.png` — analysis method distribution
- `dist_species.png` — top 25 species
- `dist_raw_data_types.png` — raw format distribution (multi-value exploded)

---

## Step 2 — Enrich with Detail Pages + LLM Classification

**Script:** `scripts/enrich_and_classify.py`

Runs in two optional steps, each selectable with `--steps`:

- **`detail`** — scrapes individual study pages for Study Summary, MS Type, MS Instrument, Ion Mode, Sample Type/Count, Units, Publications
- **`llm`** — classifies Study Title using a local Ollama LLM (`deepseek-r1:8b` by default), adding Targeted/Untargeted and Metabolomics/Lipidomics labels

Features: crash-safe checkpointing (atomic write after every study), auto-resume, stratified test-mode sampling.

### Usage

```bash
# Both steps, full dataset
python scripts/enrich_and_classify.py \
    --input  data/metabolomics_workbench_all_studies.csv \
    --output results/studies_enriched.csv

# Detail scraping only, test on 20 random studies from 2022+
python scripts/enrich_and_classify.py \
    --input  data/metabolomics_workbench_all_studies.csv \
    --output results/studies_enriched.csv \
    --steps detail --test-n 20 --min-year 2022

# LLM classification only, different model
python scripts/enrich_and_classify.py \
    --input  data/metabolomics_workbench_all_studies.csv \
    --output results/studies_enriched.csv \
    --steps llm --model llama3:8b
```

### CLI Reference

| Argument | Default | Description |
|---|---|---|
| `--input` / `-i` | — | Input CSV path (required) |
| `--output` / `-o` | — | Output CSV path (required) |
| `--steps` / `-s` | `detail,llm` | Comma-separated list of steps |
| `--test-n` / `-n` | `None` (all) | Number of studies to sample for testing |
| `--min-year` | `2020` | Minimum release year for test sampling |
| `--model` / `-m` | `deepseek-r1:8b` | Ollama model name for LLM step |

### New columns added

| Column | Description |
|---|---|
| Study_Summary | Study description text |
| MS_Type | Ionization type(s) (`ESI`, `EI`, `API`, …) |
| MS_Instrument | Instrument name(s) |
| Ion_Mode | Positive / Negative / Both |
| Sample_Type | Biological sample type |
| Sample_Count | Number of samples (from the sample table) |
| Units | Measurement units |
| Publications | External DOIs and PMIDs |
| Analysis_Focus_LLM | `Targeted` / `Untargeted` / `Unknown` |
| Study_Type_LLM | `Metabolomics` / `Lipidomics` / `Other` / `Unknown` |

### LLM Requirement

The `llm` step requires [Ollama](https://ollama.ai) running locally:

```bash
ollama serve                    # start daemon
ollama pull deepseek-r1:8b     # pull model (~4.7 GB)
```

---

## Step 3 — Download Raw Data & Run Peak Picking

**Script:** `scripts/peak_picking_pipeline.py`

For a given Study ID:
1. Downloads the study design (Factors) via the MW REST API → `factors.csv`
2. Locates and downloads the raw data archive (`.7z` / `.zip`)
3. Extracts only mzML / mzXML / mzdata.xml files
4. Runs `peak_picking.py` on each file → `{sample}.csv`
5. Deletes the source raw files after successful conversion
6. Saves everything under `results/peaks/{STUDY_ID}/`

### Usage

```bash
# Full pipeline for one study (all files)
python scripts/peak_picking_pipeline.py ST001689

# Quick test: process only 1 file, use simple peak picking
python scripts/peak_picking_pipeline.py ST001689 \
    --max-files 1 --simple

# Custom output directory
python scripts/peak_picking_pipeline.py ST001689 \
    --out-dir /data/peaks --max-files 3

# Keep the downloaded archive (default: deleted after extraction)
python scripts/peak_picking_pipeline.py ST001689 --keep-archive
```

### CLI Reference

| Argument | Default | Description |
|---|---|---|
| `study_id` | — | Study ID (required, positional) |
| `--out-dir` | `results/peaks` | Base output directory |
| `--max-files` | `None` (all) | Max raw files to extract and peak-pick |
| `--simple` | false | Use simple peak picking instead of FeatureFinderMetabo |
| `--mz-tolerance` | `10.0` ppm | m/z tolerance for MS2 matching |
| `--rt-tolerance` | `30.0` s | RT tolerance for MS2 matching |
| `--intensity-threshold` | `1000.0` | Minimum intensity cutoff |
| `--keep-archive` | false | Keep downloaded archive after extraction |

### Requirements

```bash
pip install requests beautifulsoup4 py7zr tqdm pyopenms
```

### Output layout

```
results/peaks/{STUDY_ID}/
├── factors.csv          # Sample metadata (sample_id, factors, raw_data filename…)
└── peaks/
    ├── sample_0001.csv  # Peak features for each raw file
    ├── sample_0002.csv
    └── …
```

Each peak CSV contains:

| Column | Description |
|---|---|
| feature_id | Sequential feature index |
| precursor_mz | m/z of detected feature |
| rt | Retention time (seconds) |
| rt_start / rt_end | RT range |
| intensity | Peak intensity |
| charge | Charge state |
| quality | Feature quality score |
| MS2 | Matched MS2 spectrum as JSON `[[mz, int], …]` |

---

## Interactive Test Pipeline

**Notebook:** `pipeline_test.ipynb`

An end-to-end Jupyter notebook that:
1. Loads the master study CSV
2. Applies all filters:
   - Species = `Homo sapiens`
   - `Analysis_normalized` ∈ {`LC-MS`, `DI-MS`}
   - `Raw_Data_Types_normalized` contains `mzML`
   - `Data_Size_Per_Sample_MB` > 10
   - Study Title or Summary contains `lipid`/`lipidomics` (case-insensitive)
   - `Analysis_Focus_LLM` ∈ {`Untargeted`, `Unknown`}
3. Randomly selects 2 studies from the filtered set
4. Runs the peak-picking pipeline on those 2 studies
5. Inspects the output peak CSVs

```bash
jupyter notebook pipeline_test.ipynb
```

---

## Notes & Caveats

- **Archive format:** Metabolomics Workbench uses `.7z` archives. `py7zr` is required (`pip install py7zr`). Some older studies may use `.zip`.
- **Archive sizes:** Raw data archives range from a few hundred MB to several GB. Ensure you have sufficient disk space before running the pipeline.
- **LLM speed:** `deepseek-r1:8b` averages ~2–5 seconds per classification on an M-series Mac. Running on 4,000+ studies takes several hours; consider using a smaller model or filtering first.
- **Site structure:** The Metabolomics Workbench HTML structure may change over time. The `--min-year` option in the detail step allows testing across different release years to catch any structural changes.
- **Peak picking fallback:** If `FeatureFinderMetabo` fails (e.g. data format not supported), the pipeline automatically falls back to the simple peak picking algorithm.

---

## Dependencies

```bash
pip install \
    pandas requests beautifulsoup4 \
    tqdm matplotlib \
    py7zr \
    pyopenms numpy \
    ollama
```

For Ollama, see [https://ollama.ai](https://ollama.ai).
