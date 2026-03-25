"""
Download all studies from Metabolomics Workbench and normalize
Analysis, Species, and raw data type columns.
Produces:
  - metabolomics_workbench_all_studies.csv
  - plots/dist_analysis.png
  - plots/dist_species.png
  - plots/dist_raw_data_types.png
"""

import os
import re
import math
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup
from io import StringIO
import matplotlib
matplotlib.use("Agg")           # headless rendering
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

BASE_URL       = "https://www.metabolomicsworkbench.org/data/DRCCStudySummary.php"
RESULTS_PER_PAGE = 1000
OUT_CSV  = "/Users/bowen/Desktop/metabolomics_workbench/metabolomics_workbench_all_studies.csv"
PLOT_DIR = "/Users/bowen/Desktop/metabolomics_workbench/plots"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# ──────────────────────────────────────────────────────────────
# SIZE PARSING
# ──────────────────────────────────────────────────────────────

def parse_size_to_mb(size_str: str) -> float | None:
    """
    Convert a human-readable size string into megabytes (float).

    Examples:
        "7.3G"   →  7475.2   (7.3 × 1024)
        "551.1M" →  551.1
        "12.6K"  →  0.0123   (12.6 / 1024)
        "Not available" → None
    """
    if not isinstance(size_str, str):
        return None
    size_str = size_str.strip()
    m = re.match(r"^([\d.]+)\s*([GMKTP]?)$", size_str, re.IGNORECASE)
    if not m:
        return None
    value = float(m.group(1))
    unit  = m.group(2).upper()
    multiplier = {
        "G": 1024.0,
        "M": 1.0,
        "K": 1.0 / 1024.0,
        "T": 1024.0 * 1024.0,
        "P": 1024.0 * 1024.0 * 1024.0,
        "" : 1.0,   # assume MB if no unit
    }
    return round(value * multiplier.get(unit, 1.0), 4)


# ──────────────────────────────────────────────────────────────
# FETCH & PARSE
# ──────────────────────────────────────────────────────────────

def fetch_page_html(start, end, page_num):
    """POST the study summary form with explicit start/end row numbers."""
    data = {
        "an": "",
        "Mode": "StudySummary",
        "ResultsPerPage": RESULTS_PER_PAGE,
        "CurrentResultsPageNum": page_num,
        "CurrentStartResultsNum": start,
        "CurrentEndResultsNum": end,
        "SortBy": "release_date",
        "AscDesc": "desc",
    }
    resp = requests.post(BASE_URL, data=data, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return resp.text


def get_total_count(html):
    m = re.search(
        r"results\s+\d[\d,]*\s+to\s+\d[\d,]*\s+of\s+([\d,]+)", html, re.IGNORECASE
    )
    return int(m.group(1).replace(",", "")) if m else None


def parse_download_cells(html):
    """
    Walk every data row's last cell (Download column) and return two
    parallel lists:
      raw_formats : e.g. "mzML, raw(Thermo)"  → kept verbatim for later split
      data_sizes  : e.g. "7.3G", "551.1M", "Not available"
    """
    soup = BeautifulSoup(html, "html.parser")
    raw_formats = []
    data_sizes  = []

    for table in soup.find_all("table"):
        ths = [th.get_text(strip=True) for th in table.find_all("th")]
        if "Study ID" not in ths or "Species" not in ths:
            continue

        tbody = table.find("tbody") or table
        for tr in tbody.find_all("tr"):
            cells = tr.find_all("td")
            if not cells or len(cells) < 4:
                continue
            cell_text = cells[-1].get_text(strip=True)

            # ── data size ─────────────────────────────────────
            size_m = re.search(r"Uploaded data \(([^)]+)\)", cell_text, re.IGNORECASE)
            data_sizes.append(size_m.group(1) if size_m else "Not available")

            # ── raw format (greedy → handles nested parens like raw(Thermo)) ──
            fmt_m = re.search(r"\(Data format:(.+)\)", cell_text, re.IGNORECASE)
            if fmt_m:
                raw_formats.append(fmt_m.group(1).strip())
            else:
                raw_formats.append("Not available")

        break   # only the study table

    return raw_formats, data_sizes


def fetch_page_df(page_num, start=None, end=None):
    if start is None:
        start = (page_num - 1) * RESULTS_PER_PAGE + 1
    if end is None:
        end = page_num * RESULTS_PER_PAGE

    html  = fetch_page_html(start, end, page_num)
    total = get_total_count(html) if page_num == 1 else None

    try:
        dfs = pd.read_html(StringIO(html))
    except ValueError:
        return None, total

    df = None
    for candidate in dfs:
        cols = [str(c) for c in candidate.columns]
        if any("Study ID" in c or "StudyID" in c for c in cols):
            df = candidate
            break

    if df is None:
        return None, total

    df.columns = [str(c).strip() for c in df.columns]

    # Drop the raw Download column (links → not useful as text)
    dl_col = next((c for c in df.columns if c.lower().startswith("download")), None)
    if dl_col:
        df = df.drop(columns=[dl_col])

    # Attach parsed download info
    raw_formats, data_sizes = parse_download_cells(html)

    def _pad(lst, target):
        while len(lst) < target:
            lst.append("Not available")
        return lst[: target]

    df["Raw Data Types"] = _pad(raw_formats, len(df))
    df["Data Size"]      = _pad(data_sizes,  len(df))

    return df, total


def get_all_data():
    print("Fetching page 1 to get total count...")
    df1, total = fetch_page_df(1)
    if df1 is None:
        print("ERROR: could not parse table on page 1")
        return None

    print(f"  Total studies: {total}")
    total_pages = math.ceil(total / RESULTS_PER_PAGE)
    print(f"  Pages to fetch: {total_pages}")
    all_dfs = [df1]

    for page in range(2, total_pages + 1):
        start = (page - 1) * RESULTS_PER_PAGE + 1
        end   = min(page * RESULTS_PER_PAGE, total)
        print(f"  Fetching page {page}/{total_pages} (rows {start}–{end})...")
        try:
            df_page, _ = fetch_page_df(page, start=start, end=end)
            if df_page is not None:
                all_dfs.append(df_page)
            time.sleep(0.5)
        except Exception as e:
            print(f"  ERROR on page {page}: {e}")

    df = pd.concat(all_dfs, ignore_index=True)
    print(f"  Rows collected: {len(df)}")
    return df


# ──────────────────────────────────────────────────────────────
# NORMALIZATION MAPS
# ──────────────────────────────────────────────────────────────

ANALYSIS_MAP = [
    (r"UPLC.?MS|UHPLC.?MS|HPLC.?MS|LC.?MS(/MS)?|Liquid Chromatography.{0,10}Mass Spec",
     "LC-MS"),
    (r"GC.?MS(/MS)?|Gas Chromatography.{0,10}Mass Spec", "GC-MS"),
    (r"\bNMR\b|Nuclear Magnetic Resonance|^1H.?NMR|^13C.?NMR", "NMR"),
    (r"CE.?MS(/MS)?|Capillary Electrophoresis.{0,10}MS", "CE-MS"),
    (r"MALDI.?MS|MALDI.?TOF|MALDI", "MALDI-MS"),
    (r"MS\s*\(\s*Dir\.?\s*Inf\.?\s*\)|Direct Infusion|FIA.?MS|Flow Injection", "DI-MS"),
    (r"DESI.?MS|Desorption Electrospray", "DESI-MS"),
    (r"ICR.?MS|FT.?ICR|Fourier Transform Ion Cyclotron", "FT-ICR-MS"),
    (r"\bIMS\b|Ion Mobility", "IMS"),
    (r"APCI.?MS|Atmospheric Pressure Chemical Ionization", "APCI-MS"),
    (r"API.?MS|Atmospheric Pressure Ionization", "API-MS"),
]

SPECIES_MAP = [
    (r"Homo\s+sapiens|Human", "Homo sapiens"),
    (r"Mus\s+musculus|\bMouse\b|\bMice\b", "Mus musculus"),
    (r"Rattus\s+norvegicus|\bRat\b|\bRats\b", "Rattus norvegicus"),
    (r"Arabidopsis\s+thaliana|Arabidopsis", "Arabidopsis thaliana"),
    (r"Escherichia\s+coli|E\.\s*coli", "Escherichia coli"),
    (r"Saccharomyces\s+cerevisiae|\bYeast\b|Baker.s yeast", "Saccharomyces cerevisiae"),
    (r"Danio\s+rerio|Zebrafish|zebra fish", "Danio rerio"),
    (r"Drosophila\s+melanogaster|Fruit fly", "Drosophila melanogaster"),
    (r"Caenorhabditis\s+elegans|C\.\s*elegans", "Caenorhabditis elegans"),
    (r"Sus\s+scrofa|\bPig\b|\bSwine\b|\bPorcine\b", "Sus scrofa"),
    (r"Bos\s+taurus|\bCattle\b|\bBovine\b|\bCow\b", "Bos taurus"),
    (r"Oryza\s+sativa|Rice", "Oryza sativa"),
    (r"Zea\s+mays|Maize|\bCorn\b", "Zea mays"),
    (r"Glycine\s+max|Soybean|Soya", "Glycine max"),
    (r"Solanum\s+lycopersicum|Tomato", "Solanum lycopersicum"),
    (r"Canis\s+lupus\s+familiaris|Canis\s+familiaris|\bDog\b|\bCanine\b",
     "Canis lupus familiaris"),
    (r"Felis\s+catus|\bCat\b|\bFeline\b", "Felis catus"),
    (r"Oryctolagus\s+cuniculus|Rabbit", "Oryctolagus cuniculus"),
    (r"Macaca\s+\w+|\bMacaque\b", "Macaca sp."),
    (r"Gallus\s+gallus|\bChicken\b|\bPoultry\b", "Gallus gallus"),
]

# Single-token raw type map (applied per comma-separated token)
RAW_TYPE_TOKEN_MAP = [
    # Open standards
    (r"^mzML$",                                 "mzML"),
    (r"^mzXML$",                                "mzXML"),
    (r"^mzdata\.xml$|^mzData$",                 "mzData"),
    (r"^imzML$",                                "imzML"),
    (r"^ibd$",                                  "imzML IBD"),
    (r"^nmrML$",                                "nmrML"),
    # Vendor: Thermo
    (r"raw\s*\(Thermo|Thermo\s*raw|\braw\b",    "Thermo RAW"),
    # Vendor: Waters
    (r"raw\s*\(Waters|Waters\s*raw",            "Waters RAW"),
    (r"^smp(bz2)?$|waters\s*smp",              "Waters SMP"),
    # Vendor: AB SCIEX / SCIEX
    (r"wiff|AB\s*SCIEX|SCIEX",                  "AB SCIEX WIFF"),
    # Vendor: Agilent
    (r"^d$|agilent|\.d\b",                      "Agilent .d"),
    # Vendor: Bruker
    (r"^fid$|bruker\s*fid",                     "Bruker FID"),
    (r"^1r$|^ser$|^baf$|bruker|nmrRaw",         "Bruker NMR"),
    (r"^mcf$|bruker\s*mcf",                     "Bruker mcf"),
    (r"^bcd$",                                  "Bruker BCD"),
    # NetCDF / CDF
    (r"^cdf$|netcdf|\.cdf\b",                   "netCDF"),
    # Shimadzu
    (r"^lcd$|shimadzu\s*lcd",                   "Shimadzu LCD"),
    (r"^qgd$|shimadzu\s*qgd",                   "Shimadzu QGD"),
    (r"^gqd$|shimadzu\s*gqd",                   "Shimadzu GQD"),
    # JEOL
    (r"^jdf$",                                  "JEOL JDF"),
    # HDF5
    (r"^h5$|^hdf5$",                            "HDF5"),
    # ABF (Reifycs/Shimadzu)
    (r"^abf$",                                  "ABF"),
    # Waters UNIFI / misc
    (r"^rdb$",                                  "Waters RDB"),
    (r"^dat$",                                  "DAT"),
    (r"^mgf$",                                  "MGF"),
    (r"^ft$",                                   "Thermo FT"),
    (r"^metdb$",                                "MetDB"),
    (r"^peg$",                                  "PEG"),
    (r"^gda$",                                  "GDA"),
    (r"^uimf$",                                 "UIMF"),
    (r"^skyd$",                                 "Skyline SKYD"),
    (r"^d01$",                                  "D01"),
    (r"^\.txt$|^txt$",                          "TXT"),
    (r"^\.xml$|^xml$",                          "XML"),
    (r"^r$",                                    "R data"),
    (r"^wmf",                                   "WMF"),
]


def _normalize_single_token(token: str) -> str:
    """Normalize one raw data-type token against RAW_TYPE_TOKEN_MAP."""
    token = token.strip()
    if not token:
        return ""
    for pattern, replacement in RAW_TYPE_TOKEN_MAP:
        if re.search(pattern, token, re.IGNORECASE):
            return replacement
    return token   # keep as-is if unknown


def normalize_raw_types_multi(val: str) -> str:
    """
    Handle comma-separated format strings.
      "mzML, raw(Thermo)"  →  "mzML; Thermo RAW"
      "Not available"      →  "Not available"
      ""  / NaN            →  "Not available"
    """
    if not isinstance(val, str):
        return "Not available"
    val = val.strip()
    if not val or val.lower() in ("not available", "tbd", "n/a", "na"):
        return "Not available"

    tokens = re.split(r",\s*", val)
    normalized, seen = [], set()
    for tok in tokens:
        norm = _normalize_single_token(tok)
        if norm and norm not in seen:
            seen.add(norm)
            normalized.append(norm)

    return "; ".join(normalized) if normalized else "Not available"


def normalize_single(val: str, map_list: list) -> str:
    """Apply ordered regex map to a single-value string."""
    if not isinstance(val, str) or not val.strip():
        return val
    for pattern, replacement in map_list:
        if re.search(pattern, val, re.IGNORECASE):
            return replacement
    return val


# ──────────────────────────────────────────────────────────────
# DISTRIBUTION PLOTS
# ──────────────────────────────────────────────────────────────

def _hbar(counts: pd.Series, title: str, xlabel: str,
          filepath: str, top_n: int = 30, color: str = "#4C72B0"):
    """Horizontal bar chart saved to *filepath*."""
    data = counts.head(top_n).iloc[::-1]          # flip so largest is on top
    fig, ax = plt.subplots(figsize=(10, max(4, len(data) * 0.38)))
    bars = ax.barh(data.index, data.values, color=color, edgecolor="white", height=0.7)

    # value labels
    for bar in bars:
        w = bar.get_width()
        ax.text(w + max(data.values) * 0.005, bar.get_y() + bar.get_height() / 2,
                f"{int(w):,}", va="center", ha="left", fontsize=8)

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlim(0, max(data.values) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot → {filepath}")


def make_plots(df: pd.DataFrame, plot_dir: str):
    os.makedirs(plot_dir, exist_ok=True)

    # 1. Analysis
    _hbar(
        df["Analysis_normalized"].value_counts(),
        title="Analysis Method Distribution (Metabolomics Workbench)",
        xlabel="Number of Studies",
        filepath=os.path.join(plot_dir, "dist_analysis.png"),
        color="#4C72B0",
    )

    # 2. Species (top 25)
    _hbar(
        df["Species_normalized"].dropna().value_counts(),
        title="Species Distribution – Top 25 (Metabolomics Workbench)",
        xlabel="Number of Studies",
        filepath=os.path.join(plot_dir, "dist_species.png"),
        top_n=25,
        color="#55A868",
    )

    # 3. Raw Data Types  ← explode multi-value entries so each format is counted individually
    exploded = (
        df["Raw_Data_Types_normalized"]
        .dropna()
        .apply(lambda v: [t.strip() for t in v.split(";")] if isinstance(v, str) else ["Not available"])
    )
    raw_counts = pd.Series(
        [fmt for sublist in exploded for fmt in sublist]
    ).value_counts()

    _hbar(
        raw_counts,
        title="Raw Data Format Distribution (Metabolomics Workbench)",
        xlabel="Number of Studies",
        filepath=os.path.join(plot_dir, "dist_raw_data_types.png"),
        color="#C44E52",
    )


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────

def main():
    df = get_all_data()
    if df is None:
        return

    print("\nColumns:", list(df.columns))
    print(f"Shape before cleaning: {df.shape}")

    # Drop header-repetition rows
    if "Study ID" in df.columns:
        df = df[df["Study ID"].astype(str).str.match(r"ST\d+")].reset_index(drop=True)
    print(f"Shape after cleaning:  {df.shape}")

    # ── Analysis normalization (single value per cell) ──────────
    df["Analysis_normalized"] = df["Analysis"].apply(
        lambda v: normalize_single(v, ANALYSIS_MAP)
    )

    # ── Species normalization (single value per cell) ────────────
    df["Species_normalized"] = df["Species"].apply(
        lambda v: normalize_single(v, SPECIES_MAP)
    )

    # ── Raw Data Types: multi-value aware normalization ──────────
    df["Raw_Data_Types_normalized"] = df["Raw Data Types"].apply(normalize_raw_types_multi)

    # ── Per-sample data size ──────────────────────────────────────
    df["Data_Size_MB"]             = df["Data Size"].apply(parse_size_to_mb)
    df["Samples_numeric"]          = pd.to_numeric(df["Samples"], errors="coerce")
    df["Data_Size_Per_Sample_MB"]  = (
        df["Data_Size_MB"] / df["Samples_numeric"]
    ).round(2)
    # Drop the helper column
    df = df.drop(columns=["Samples_numeric"])

    # ── Distributions ────────────────────────────────────────────
    print("\n=== Analysis (normalized) ===")
    print(df["Analysis_normalized"].value_counts().to_string())

    print("\n=== Species (normalized, top 25) ===")
    print(df["Species_normalized"].value_counts().head(25).to_string())

    print("\n=== Raw Data Types (normalized, per format) ===")
    exploded = (
        df["Raw_Data_Types_normalized"]
        .apply(lambda v: [t.strip() for t in v.split(";")] if isinstance(v, str) else ["Not available"])
    )
    raw_counts = pd.Series([f for sub in exploded for f in sub]).value_counts()
    print(raw_counts.to_string())

    # ── Plots ─────────────────────────────────────────────────────
    print("\nGenerating distribution plots...")
    make_plots(df, PLOT_DIR)

    # ── Save CSV ──────────────────────────────────────────────────
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows → {OUT_CSV}")
    print("Columns in CSV:", list(df.columns))


if __name__ == "__main__":
    main()
