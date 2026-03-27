"""
enrich_and_classify.py
======================
Unified enrichment + LLM classification pipeline for Metabolomics Workbench studies.

Steps (selectable via --steps):
  detail  — scrape per-study detail pages (Study Summary, MS Type, Instrument,
             Ion Mode, Sample Type/Count, Units, Publications)
  llm     — classify Study Title via local LLM (deepseek-r1:8b through Ollama)
             adding Analysis_Focus_LLM (Targeted/Untargeted) and
             Study_Type_LLM (Metabolomics/Lipidomics/Other)

Features:
  - Atomic checkpoint CSV written after every study → crash-safe
  - Auto-resume: skips Study IDs already present in the output CSV
  - Test mode: --test-n N samples N studies from release years ≥ --min-year
  - All knobs exposed as CLI arguments

Usage examples:
  # Both steps, full dataset, default model
  python enrich_and_classify.py --input all_studies.csv --output enriched.csv

  # Detail scraping only, test on 20 random studies
  python enrich_and_classify.py --input all_studies.csv --output enriched.csv \\
      --steps detail --test-n 20

  # LLM classification only, custom model, resume from existing output
  python enrich_and_classify.py --input all_studies.csv --output enriched.csv \\
      --steps llm --model llama3:8b

  # Both steps, 50 random studies from 2021 onward
  python enrich_and_classify.py --input all_studies.csv --output enriched.csv \\
      --steps detail,llm --test-n 50 --min-year 2021
"""

import argparse
import os
import re
import json
import time
import random
import functools

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

print = functools.partial(print, flush=True)


# ─────────────────────────────────────────────────────────────
# CONSTANTS / DEFAULTS
# ─────────────────────────────────────────────────────────────

DETAIL_URL  = "https://www.metabolomicsworkbench.org/data/DRCCMetadata.php"
DELAY_S     = 0.6
TIMEOUT     = 30

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

DETAIL_COLS = [
    "Study_Summary",
    "MS_Type",
    "MS_Instrument",
    "Ion_Mode",
    "Sample_Type",
    "Sample_Count",
    "Units",
    "Publications",
]

LLM_COLS = ["Analysis_Focus_LLM", "Study_Type_LLM"]

DEFAULT_MODEL = "deepseek-r1:8b"

SYSTEM_PROMPT = (
    "You are an expert in metabolomics and lipidomics. "
    "Classify the given study title and reply with ONLY a JSON object "
    "— no extra text, no markdown fences."
)

USER_TEMPLATE = """Classify this study title:
"{title}"

Rules:
- "analysis_focus": "Targeted" if the study measures specific, pre-selected metabolites/lipids;
  "Untargeted" if it uses broad, discovery-based profiling; "Unknown" if unclear.
- "study_type": "Lipidomics" if the study specifically profiles lipids;
  "Metabolomics" if it profiles general metabolites; "Other" for other omics; "Unknown" if unclear.

Reply ONLY with valid JSON, example:
{{"analysis_focus": "Untargeted", "study_type": "Metabolomics"}}"""


# ─────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────

def save_checkpoint(df: pd.DataFrame, path: str):
    """Atomically write CSV: write to .tmp then os.replace to avoid corruption."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_checkpoint(path: str) -> pd.DataFrame | None:
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"  Checkpoint found → {len(df)} rows already done, resuming…")
        return df
    return None


def sample_studies(df: pd.DataFrame, n: int, min_year: int) -> pd.DataFrame:
    """
    Sample up to *n* rows from studies released ≥ min_year,
    spread across as many different calendar years as possible.
    """
    df = df.copy()
    df["_year"] = pd.to_datetime(df["Released"], errors="coerce").dt.year
    eligible = df[df["_year"] >= min_year].dropna(subset=["_year"])

    if eligible.empty:
        print(f"  ⚠ No studies found with release year ≥ {min_year}, falling back to all rows.")
        return df.head(n)

    years = sorted(eligible["_year"].unique())
    print(f"  Available years (≥{min_year}): {[int(y) for y in years]}")

    base, extra = divmod(n, len(years))
    sampled = []
    for i, yr in enumerate(years):
        quota = base + (1 if i >= len(years) - extra else 0)
        pool  = eligible[eligible["_year"] == yr]
        quota = min(quota, len(pool))
        sampled.append(pool.sample(quota, random_state=42 + int(yr)))

    result = pd.concat(sampled, ignore_index=True).sample(frac=1, random_state=0)
    result = result.drop(columns=["_year"])
    print(f"  Sampled {len(result)} studies across {len(years)} years")
    return result.head(n)


# ─────────────────────────────────────────────────────────────
# DETAIL SCRAPING HELPERS
# ─────────────────────────────────────────────────────────────

def _text(elem) -> str:
    return elem.get_text(" ", strip=True) if elem else ""


def _bold_matches(b_elem, label: str, exact: bool = False) -> bool:
    raw = b_elem.get_text().strip().rstrip(":").strip()
    if exact:
        return raw.lower() == label.lower()
    return label.lower() in raw.lower()


def _find_bold_value(soup: BeautifulSoup, label: str, exact: bool = True) -> str:
    for b in soup.find_all("b"):
        if _bold_matches(b, label, exact=exact):
            tr = b.find_parent("tr")
            if tr:
                tds = tr.find_all("td")
                if len(tds) >= 2:
                    val = _text(tds[-1])
                    if val:
                        return val
    return ""


def _find_all_bold_values(soup: BeautifulSoup, label: str, exact: bool = True) -> list[str]:
    values = []
    for b in soup.find_all("b"):
        if _bold_matches(b, label, exact=exact):
            tr = b.find_parent("tr")
            if tr:
                tds = tr.find_all("td")
                if len(tds) >= 2:
                    val = _text(tds[-1])
                    if val:
                        values.append(val)
    return values


def _find_combined_analysis_col(soup: BeautifulSoup, col_header: str) -> list[str]:
    """
    The combined-analysis table uses nested <tr> inside <tr> (invalid HTML).
    Use recursive=False to only read direct <td> children of each <tr>.
    """
    for th in soup.find_all("th"):
        if th.get_text(strip=True).rstrip(":").strip().lower() == col_header.lower():
            tr = th.find_parent("tr")
            if tr:
                vals = [_text(td) for td in tr.find_all("td", recursive=False) if _text(td)]
                if vals:
                    return vals
    return []


def _dedup_nonempty(lst: list[str]) -> list[str]:
    seen, out = set(), []
    for item in lst:
        item = item.strip()
        if item and item.lower() not in ("n/a", "na", "none", "") and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def fetch_study_html(study_id: str) -> str | None:
    try:
        resp = requests.get(
            DETAIL_URL,
            params={"StudyID": study_id},
            headers=HTTP_HEADERS,
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.text
    except Exception as exc:
        tqdm.write(f"  [FETCH ERROR] {study_id}: {exc}")
        return None


def parse_study_detail(html: str, study_id: str) -> dict:
    """Extract detail-page fields and return a dict keyed by DETAIL_COLS."""
    soup = BeautifulSoup(html, "html.parser")
    result = {col: "" for col in DETAIL_COLS}

    # 1. Study Summary
    desc_elem = soup.find(attrs={"itemprop": "description"})
    result["Study_Summary"] = (
        _text(desc_elem) if desc_elem else _find_bold_value(soup, "Study Summary")
    )

    # 2. MS Type
    ms_types = _dedup_nonempty(
        _find_all_bold_values(soup, "MS Type")
        + _find_combined_analysis_col(soup, "MS Type")
    )
    result["MS_Type"] = "; ".join(ms_types)

    # 3. MS Instrument
    instruments = _dedup_nonempty(
        _find_all_bold_values(soup, "Instrument Name", exact=True)
        + _find_combined_analysis_col(soup, "MS instrument name")
    )
    result["MS_Instrument"] = "; ".join(instruments)

    # 4. Ion Mode
    modes = _dedup_nonempty(
        _find_all_bold_values(soup, "Ion Mode", exact=True)
        + _find_combined_analysis_col(soup, "Ion Mode")
    )
    result["Ion_Mode"] = "; ".join(modes)

    # 5. Sample Type
    result["Sample_Type"] = _find_bold_value(soup, "Sample Type")

    # 6. Sample Count (rows beginning with SA in the sample table)
    sample_count = sum(
        1 for td in soup.find_all("td")
        if re.match(r"^SA\d+$", td.get_text(strip=True))
    )
    result["Sample_Count"] = str(sample_count) if sample_count else ""

    # 7. Units
    units = _dedup_nonempty(
        _find_all_bold_values(soup, "Units", exact=True)
        + _find_combined_analysis_col(soup, "Units")
    )
    result["Units"] = "; ".join(units)

    # 8. Publications
    doi_set:  set[str] = set()
    pmid_set: set[str] = set()

    def _add_doi(raw: str):
        doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", raw.strip(), flags=re.IGNORECASE)
        doi = doi.rstrip(".),;")
        if re.match(r"10\.\d{4,}/", doi):
            doi_set.add(doi)

    for a in soup.find_all("a", href=True):
        if "doi.org" in a["href"]:
            _add_doi(a["href"])

    text_content = soup.get_text(" ")
    for m in re.finditer(r"\b(10\.\d{4,}/[^\s,;\"\'<>)(]+)", text_content, re.IGNORECASE):
        _add_doi(m.group(1))
    for m in re.finditer(r"PMID[:\s]+(\d{6,})", text_content, re.IGNORECASE):
        pmid_set.add(m.group(1))

    for label in ("Pubmed ID", "References"):
        val = _find_bold_value(soup, label, exact=False)
        if val:
            found_doi = re.search(r"10\.\d{4,}/[^\s,;\"\'<>)(]+", val)
            if found_doi:
                _add_doi(found_doi.group())
            else:
                pmid_m = re.search(r"\d{6,}", val)
                if pmid_m:
                    pmid_set.add(pmid_m.group())

    mw_dois  = sorted(d for d in doi_set if d.startswith("10.21228/"))
    ext_dois = sorted(d for d in doi_set if not d.startswith("10.21228/"))
    pubs = []
    if ext_dois:
        pubs += [f"DOI:{d}" for d in ext_dois]
    if pmid_set:
        pubs += [f"PMID:{p}" for p in sorted(pmid_set)]
    if mw_dois and not pubs:
        pubs += [f"MW-DOI:{d}" for d in mw_dois]
    result["Publications"] = " | ".join(pubs) if pubs else "Not available"

    return result


# ─────────────────────────────────────────────────────────────
# LLM CLASSIFICATION HELPERS
# ─────────────────────────────────────────────────────────────

def _extract_json(text: str) -> dict:
    """Pull the first {...} block from LLM output, stripping <think> tags."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m = re.search(r"\{[^{}]+\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {"analysis_focus": "Unknown", "study_type": "Unknown"}


def _canon_focus(val: str) -> str:
    val = str(val).strip().lower()
    if "target" in val and "untarget" not in val and "non-target" not in val:
        return "Targeted"
    if "untarget" in val or "non-target" in val or "non target" in val:
        return "Untargeted"
    return "Unknown"


def _canon_type(val: str) -> str:
    val = str(val).strip().lower()
    if "lipid" in val:
        return "Lipidomics"
    if "metabol" in val:
        return "Metabolomics"
    if "other" in val:
        return "Other"
    return "Unknown"


def classify_title(title: str, model: str) -> dict:
    """Call Ollama to classify a study title; return {analysis_focus, study_type}."""
    try:
        import ollama
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": USER_TEMPLATE.format(title=title)},
            ],
            options={"temperature": 0.0},
        )
        raw    = resp["message"]["content"]
        result = _extract_json(raw)
        result["analysis_focus"] = _canon_focus(result.get("analysis_focus", "Unknown"))
        result["study_type"]     = _canon_type(result.get("study_type",     "Unknown"))
        return result
    except Exception as exc:
        tqdm.write(f"    [LLM ERROR] {exc}")
        return {"analysis_focus": "Unknown", "study_type": "Unknown"}


def check_ollama(model: str) -> bool:
    """Return True if Ollama is running and the model is available."""
    try:
        import ollama
        list_resp  = ollama.list()
        available  = [m.model for m in list_resp.models]
        if not any(model in m for m in available):
            print(f"  ⚠  Model '{model}' not found. Available: {available}")
            print(f"     Pull with:  ollama pull {model}")
            return False
        print(f"  Ollama model '{model}' ready ✓")
        return True
    except Exception as e:
        print(f"  ✗ Cannot connect to Ollama: {e}")
        print("    Make sure Ollama is running:  ollama serve")
        return False


# ─────────────────────────────────────────────────────────────
# PIPELINE STEPS
# ─────────────────────────────────────────────────────────────

def run_detail_step(df: pd.DataFrame, done_ids: set, accumulated: list,
                    output_path: str) -> pd.DataFrame:
    """
    For each row in df not already in done_ids:
      fetch detail page → parse → merge → checkpoint.
    Returns the accumulated DataFrame.
    """
    pending = df[~df["Study ID"].astype(str).isin(done_ids)]
    print(f"\n[detail] Pending: {len(pending)} | Already done: {len(done_ids)}")

    if pending.empty:
        print("[detail] Nothing to do — all studies already enriched.")
        return pd.DataFrame(accumulated)

    # Pre-fill new columns with empty strings in the base rows
    pbar = tqdm(
        pending.iterrows(), total=len(pending),
        desc="Enriching", unit="study", dynamic_ncols=True,
    )
    for _, row in pbar:
        sid   = str(row["Study ID"])
        title = str(row.get("Study Title", ""))[:55]
        pbar.set_description(sid)
        pbar.set_postfix_str(title)

        html = fetch_study_html(sid)
        enrichment = (
            parse_study_detail(html, sid)
            if html is not None
            else {col: "FETCH_ERROR" for col in DETAIL_COLS}
        )

        enriched_row = row.copy()
        for col in DETAIL_COLS:
            enriched_row[col] = enrichment.get(col, "")
        accumulated.append(enriched_row)

        save_checkpoint(pd.DataFrame(accumulated), output_path)
        pbar.set_postfix_str(
            f"{title} | {enrichment.get('MS_Type','?')} | {enrichment.get('Sample_Type','?')}"
        )
        time.sleep(DELAY_S)

    return pd.DataFrame(accumulated)


def run_llm_step(df: pd.DataFrame, output_path: str, model: str) -> pd.DataFrame:
    """
    Classify Study Title for every row missing Analysis_Focus_LLM.
    Checkpoints after every row.
    """
    if not check_ollama(model):
        print("[llm] Skipping LLM step — Ollama unavailable.")
        return df

    # Determine which rows still need classification
    needs_llm = (
        df["Analysis_Focus_LLM"].isna() | (df["Analysis_Focus_LLM"] == "")
        if "Analysis_Focus_LLM" in df.columns
        else pd.Series([True] * len(df), index=df.index)
    )
    pending_idx = df[needs_llm].index
    print(f"\n[llm] Pending classification: {len(pending_idx)} rows")

    if len(pending_idx) == 0:
        print("[llm] Nothing to do — all rows already classified.")
        return df

    # Ensure columns exist
    for col in LLM_COLS:
        if col not in df.columns:
            df[col] = ""

    # Cast to object dtype — when a prior --steps detail run saved the checkpoint
    # with no LLM values, those columns are all-NaN and pandas infers float64 on
    # reload.  Assigning a string via .at[] then raises:
    #   TypeError: Invalid value 'Untargeted' for dtype 'float64'
    # Casting to object dtype allows mixed str/NaN storage (pandas 2.x compatible).
    for col in LLM_COLS:
        df[col] = df[col].astype(object)

    pbar = tqdm(pending_idx, total=len(pending_idx), desc="Classifying", unit="study")
    for idx in pbar:
        sid   = str(df.at[idx, "Study ID"])
        title = str(df.at[idx, "Study Title"])
        pbar.set_description(f"ID: {sid}")

        res = classify_title(title, model)
        df.at[idx, "Analysis_Focus_LLM"] = res["analysis_focus"]
        df.at[idx, "Study_Type_LLM"]     = res["study_type"]

        pbar.set_postfix(focus=res["analysis_focus"], type=res["study_type"])
        save_checkpoint(df, output_path)

    return df


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Enrich + LLM-classify Metabolomics Workbench studies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--input",  "-i", required=True,
                   help="Input CSV (e.g. metabolomics_workbench_all_studies.csv)")
    p.add_argument("--output", "-o", required=True,
                   help="Output CSV path (checkpointed after every study)")
    p.add_argument("--steps",  "-s", default="detail,llm",
                   help="Comma-separated list of steps to run: detail, llm  (default: detail,llm)")
    p.add_argument("--test-n", "-n", type=int, default=None,
                   help="Process only N randomly sampled studies (default: all)")
    p.add_argument("--min-year", type=int, default=2020,
                   help="Minimum release year when sampling (default: 2020)")
    p.add_argument("--model", "-m", default=DEFAULT_MODEL,
                   help=f"Ollama model for LLM step (default: {DEFAULT_MODEL})")
    return p.parse_args()


def main():
    args   = parse_args()
    steps  = {s.strip().lower() for s in args.steps.split(",")}
    valid  = {"detail", "llm"}
    bad    = steps - valid
    if bad:
        print(f"✗ Unknown step(s): {bad}. Choose from: {valid}")
        return

    # ── Load input ────────────────────────────────────────────
    print(f"Loading input: {args.input}")
    try:
        df_full = pd.read_csv(args.input)
    except FileNotFoundError:
        print(f"✗ File not found: {args.input}")
        return
    print(f"  Total rows: {len(df_full)}")

    # ── Subset if test mode ────────────────────────────────────
    if args.test_n is not None:
        print(f"\nTEST MODE — sampling {args.test_n} studies from years ≥ {args.min_year}")
        to_process = sample_studies(df_full, args.test_n, args.min_year)
    else:
        to_process = df_full.copy()
        print(f"\nFULL MODE — {len(to_process)} studies")

    # ── Resume from checkpoint ─────────────────────────────────
    done_df = load_checkpoint(args.output)
    done_ids: set[str] = set()
    accumulated: list = []

    if done_df is not None:
        done_ids    = set(done_df["Study ID"].astype(str))
        accumulated = [row for _, row in done_df.iterrows()]

    # ── Step: detail ──────────────────────────────────────────
    if "detail" in steps:
        result_df = run_detail_step(to_process, done_ids, accumulated, args.output)
    else:
        # No detail step — build a working DataFrame from checkpoint or input
        if done_df is not None:
            result_df = done_df.copy()
        else:
            result_df = to_process.copy()
            # Add empty detail columns so the CSV schema is consistent
            for col in DETAIL_COLS:
                if col not in result_df.columns:
                    result_df[col] = ""
            save_checkpoint(result_df, args.output)

    # ── Step: llm ─────────────────────────────────────────────
    if "llm" in steps:
        result_df = run_llm_step(result_df, args.output, args.model)

    # ── Final save & summary ──────────────────────────────────
    save_checkpoint(result_df, args.output)
    print(f"\n✓ Done — {len(result_df)} rows → {args.output}")
    print("  Columns:", list(result_df.columns))

    if "MS_Type" in result_df.columns:
        print("\n=== MS_Type distribution ===")
        print(result_df["MS_Type"].value_counts().head(10).to_string())

    if "Analysis_Focus_LLM" in result_df.columns:
        print("\n=== Analysis_Focus_LLM distribution ===")
        print(result_df["Analysis_Focus_LLM"].value_counts().to_string())

    if "Study_Type_LLM" in result_df.columns:
        print("\n=== Study_Type_LLM distribution ===")
        print(result_df["Study_Type_LLM"].value_counts().to_string())


if __name__ == "__main__":
    main()
