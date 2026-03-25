"""
Enrich Metabolomics Workbench records with detail-page fields:
  Study Summary, MS Type, Sample Type + count, Units, Publications

Key features:
  - Saves a checkpoint CSV after EVERY study → crash-safe
  - Resumes automatically from the last checkpoint (skips already-done IDs)
  - Test mode: 20 randomly-sampled studies spanning ≥ 4 different release years
    after 2020 (to catch any site-structure changes over time)
  - tqdm progress bar with live status
"""

import os
import re
import time
import random
import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
import functools

print = functools.partial(print, flush=True)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
CSV_IN      = "/Users/bowen/Desktop/metabolomics_workbench/metabolomics_workbench_all_studies.csv"
CSV_OUT     = "/Users/bowen/Desktop/metabolomics_workbench/result/studies_enriched.csv"

TEST_N      = 20          # number of studies in test run; None = full dataset
MIN_YEAR    = 2020        # only sample studies released from this year onward
DELAY_S     = 0.6         # polite delay between requests
TIMEOUT     = 30          # HTTP timeout in seconds

DETAIL_URL  = "https://www.metabolomicsworkbench.org/data/DRCCMetadata.php"
HEADERS     = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# New columns we will add
NEW_COLS = [
    "Study_Summary",
    "MS_Type",
    "MS_Instrument",
    "Ion_Mode",
    "Sample_Type",
    "Sample_Count",
    "Units",
    "Publications",
]

# ─────────────────────────────────────────────────────────────
# HTML HELPERS
# ─────────────────────────────────────────────────────────────

def _text(elem) -> str:
    """Safe get_text from a BS4 element."""
    return elem.get_text(" ", strip=True) if elem else ""


def _bold_matches(b_elem, label: str, exact: bool = False) -> bool:
    """
    Return True if the <b> element's text matches *label*.
    exact=True  → full text must equal label (ignoring trailing colon & whitespace)
    exact=False → label appears anywhere in the text (case-insensitive)
    """
    raw = b_elem.get_text().strip().rstrip(":").strip()
    if exact:
        return raw.lower() == label.lower()
    return label.lower() in raw.lower()


def _find_bold_value(soup: BeautifulSoup, label: str, exact: bool = True) -> str:
    """
    Find  <b>LABEL</b>  anywhere in the page and return the text of the
    adjacent <td> (the pattern used throughout DRCCMetadata pages).
    exact=True (default) requires a full match so 'MS Type' won't match
    'MS instrument type'.
    """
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
    """Like _find_bold_value but collects every occurrence (for multi-entry tables)."""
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
    The combined-analysis table uses nested <tr> inside <tr> (invalid HTML,
    but common on this site).  The structure per field is:
       <tr>
         <th>Field Name</th>
         <td>val1</td><td>val2</td>…   ← DIRECT children only
         <tr>…nested fields…</tr>
       </tr>
    Using recursive=False on find_all avoids pulling values from nested rows.
    Exact header matching prevents 'MS instrument type' matching 'MS Type'.
    """
    for th in soup.find_all("th"):
        # Exact match: strip trailing colon/whitespace then compare
        if th.get_text(strip=True).rstrip(":").strip().lower() == col_header.lower():
            tr = th.find_parent("tr")
            if tr:
                # recursive=False → only direct <td> children of this <tr>
                vals = [_text(td) for td in tr.find_all("td", recursive=False) if _text(td)]
                if vals:
                    return vals
    return []


# ─────────────────────────────────────────────────────────────
# FETCH & PARSE
# ─────────────────────────────────────────────────────────────

def fetch_study_html(study_id: str) -> str | None:
    try:
        resp = requests.get(
            DETAIL_URL,
            params={"StudyID": study_id},
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.text
    except Exception as exc:
        tqdm.write(f"  [FETCH ERROR] {study_id}: {exc}")
        return None


def parse_study_detail(html: str, study_id: str) -> dict:
    """
    Extract the enrichment fields from a study detail HTML page.
    Returns a dict with keys matching NEW_COLS.
    """
    soup = BeautifulSoup(html, "html.parser")
    result = {col: "" for col in NEW_COLS}

    # ── 1. Study Summary ───────────────────────────────────────
    # Preferred: Schema.org itemprop="description"
    desc_elem = soup.find(attrs={"itemprop": "description"})
    if desc_elem:
        result["Study_Summary"] = _text(desc_elem)
    else:
        result["Study_Summary"] = _find_bold_value(soup, "Study Summary")

    # ── 2. MS Type (ionization) ────────────────────────────────
    # The dedicated MS-section table uses <b>MS Type:</b> per entry,
    # but the Combined Analysis table uses <th>MS Type</th> (transposed).
    # Collect from both sources then deduplicate.
    ms_types_bold = _find_all_bold_values(soup, "MS Type")
    ms_types_th   = _find_combined_analysis_col(soup, "MS Type")
    ms_types = _dedup_nonempty(ms_types_bold + ms_types_th)
    result["MS_Type"] = "; ".join(ms_types)

    # ── 3. MS Instrument ──────────────────────────────────────
    # Per-analysis section uses <b>Instrument Name:</b>;
    # Combined-analysis table uses <th>MS instrument name</th>
    instr_bold = _find_all_bold_values(soup, "Instrument Name", exact=True)
    instr_th   = _find_combined_analysis_col(soup, "MS instrument name")
    instruments = _dedup_nonempty(instr_bold + instr_th)
    result["MS_Instrument"] = "; ".join(instruments)

    # ── 4. Ion Mode ───────────────────────────────────────────
    mode_bold = _find_all_bold_values(soup, "Ion Mode", exact=True)
    mode_th   = _find_combined_analysis_col(soup, "Ion Mode")
    modes = _dedup_nonempty(mode_bold + mode_th)
    result["Ion_Mode"] = "; ".join(modes)

    # ── 5. Sample Type ────────────────────────────────────────
    result["Sample_Type"] = _find_bold_value(soup, "Sample Type")

    # ── 6. Sample Count ───────────────────────────────────────
    # Count data rows in the Factors/Sample table (rows that have a
    # cell starting with "SA" — the mb_sample_id prefix)
    sample_count = 0
    for td in soup.find_all("td"):
        txt = td.get_text(strip=True)
        if re.match(r"^SA\d+$", txt):
            sample_count += 1
    result["Sample_Count"] = str(sample_count) if sample_count else ""

    # ── 7. Units ──────────────────────────────────────────────
    units_bold = _find_all_bold_values(soup, "Units", exact=True)
    units_th   = _find_combined_analysis_col(soup, "Units")
    units = _dedup_nonempty(units_bold + units_th)
    result["Units"] = "; ".join(units)

    # ── 8. Publications ───────────────────────────────────────
    # Collect all DOIs and PMIDs, normalise, and deduplicate.
    doi_set:  set[str] = set()
    pmid_set: set[str] = set()

    def _add_doi(raw: str):
        # Strip common prefixes and trailing junk
        doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", raw.strip(), flags=re.IGNORECASE)
        doi = doi.rstrip(".),;")
        if re.match(r"10\.\d{4,}/", doi):
            doi_set.add(doi)

    # a) Anchor tags pointing to doi.org
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "doi.org" in href:
            _add_doi(href)

    # b) Bare DOI patterns anywhere in the page text
    text_content = soup.get_text(" ")
    for m in re.finditer(r"\b(10\.\d{4,}/[^\s,;\"\'<>)(]+)", text_content, re.IGNORECASE):
        _add_doi(m.group(1))

    # c) PubMed IDs
    for m in re.finditer(r"PMID[:\s]+(\d{6,})", text_content, re.IGNORECASE):
        pmid_set.add(m.group(1))

    # d) Explicit bold label "Pubmed ID" / "References" (may add non-DOI text)
    for label in ("Pubmed ID", "References"):
        val = _find_bold_value(soup, label, exact=False)
        if val:
            # Try to pull out DOIs/PMIDs from the value; otherwise keep as-is
            found_doi = re.search(r"10\.\d{4,}/[^\s,;\"\'<>)(]+", val)
            if found_doi:
                _add_doi(found_doi.group())
            else:
                pmid_m = re.search(r"\d{6,}", val)
                if pmid_m:
                    pmid_set.add(pmid_m.group())

    # Separate MW-internal DOIs (10.21228/…) from external publication DOIs
    mw_dois  = sorted(d for d in doi_set if d.startswith("10.21228/"))
    ext_dois = sorted(d for d in doi_set if not d.startswith("10.21228/"))

    pubs_parts = []
    if ext_dois:
        pubs_parts += [f"DOI:{d}" for d in ext_dois]
    if pmid_set:
        pubs_parts += [f"PMID:{p}" for p in sorted(pmid_set)]
    if mw_dois and not pubs_parts:           # only show MW DOI if nothing else found
        pubs_parts += [f"MW-DOI:{d}" for d in mw_dois]

    result["Publications"] = " | ".join(pubs_parts) if pubs_parts else "Not available"

    return result


def _dedup_nonempty(lst: list[str]) -> list[str]:
    seen, out = set(), []
    for item in lst:
        item = item.strip()
        if item and item.lower() not in ("n/a", "na", "none", "") and item not in seen:
            seen.add(item)
            out.append(item)
    return out


# ─────────────────────────────────────────────────────────────
# STUDY SAMPLING
# ─────────────────────────────────────────────────────────────

def sample_studies(df: pd.DataFrame, n: int, min_year: int) -> pd.DataFrame:
    """
    Return up to *n* rows sampled from studies released ≥ min_year,
    spread across as many different calendar years as possible.
    """
    df = df.copy()
    df["_year"] = pd.to_datetime(df["Released"], errors="coerce").dt.year
    eligible   = df[df["_year"] >= min_year].dropna(subset=["_year"])

    if eligible.empty:
        print(f"⚠  No studies found with release year ≥ {min_year}")
        return df.head(n)

    years = sorted(eligible["_year"].unique())
    print(f"  Available years (≥{min_year}): {[int(y) for y in years]}")

    # Allocate slots across years; remainder goes to most-recent years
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
# CHECKPOINT HELPERS
# ─────────────────────────────────────────────────────────────

def load_checkpoint(path: str) -> pd.DataFrame | None:
    """Return existing output CSV if it exists, else None."""
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"  Checkpoint found → {len(df)} already done, resuming…")
        return df
    return None


def save_checkpoint(df: pd.DataFrame, path: str):
    """Atomically write to a temp file then rename, so a crash mid-write won't corrupt."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print(f"Loading: {CSV_IN}")
    df_full = pd.read_csv(CSV_IN)
    print(f"  Total rows in source: {len(df_full)}")

    # ── Select studies to process ──────────────────────────────
    if TEST_N is not None:
        print(f"\nTEST MODE — sampling {TEST_N} studies from years ≥ {MIN_YEAR}")
        to_process = sample_studies(df_full, TEST_N, MIN_YEAR)
    else:
        to_process = df_full.copy()
        print(f"\nFULL MODE — {len(to_process)} studies")

    # ── Resume from checkpoint ─────────────────────────────────
    done_df = load_checkpoint(CSV_OUT)
    done_ids: set[str] = set()
    accumulated: list[pd.Series] = []

    if done_df is not None:
        done_ids = set(done_df["Study ID"].astype(str))
        # Re-attach already-enriched rows so the final CSV is complete
        accumulated = [row for _, row in done_df.iterrows()]

    pending = to_process[~to_process["Study ID"].astype(str).isin(done_ids)]
    print(f"  Pending: {len(pending)} | Already done: {len(done_ids)}\n")

    if pending.empty:
        print("Nothing left to do — all studies already enriched.")
        return

    # ── Main loop ──────────────────────────────────────────────
    pbar = tqdm(
        pending.iterrows(),
        total=len(pending),
        desc="Enriching",
        unit="study",
        dynamic_ncols=True,
    )

    for _, row in pbar:
        sid   = str(row["Study ID"])
        title = str(row.get("Study Title", ""))[:55]
        pbar.set_description(f"{sid}")
        pbar.set_postfix_str(title)

        html = fetch_study_html(sid)
        if html is None:
            enrichment = {col: "FETCH_ERROR" for col in NEW_COLS}
        else:
            enrichment = parse_study_detail(html, sid)

        # Merge enrichment into the row
        enriched_row = row.copy()
        for col in NEW_COLS:
            enriched_row[col] = enrichment.get(col, "")

        accumulated.append(enriched_row)

        # ── Save after EVERY study ─────────────────────────────
        checkpoint_df = pd.DataFrame(accumulated)
        save_checkpoint(checkpoint_df, CSV_OUT)

        pbar.set_postfix_str(f"{title} | {enrichment.get('MS_Type','?')} | {enrichment.get('Sample_Type','?')}")
        time.sleep(DELAY_S)

    # ── Final summary ──────────────────────────────────────────
    final_df = pd.DataFrame(accumulated)
    print(f"\n✓ Done — {len(final_df)} rows → {CSV_OUT}")

    print("\n=== Study_Summary (first 100 chars each) ===")
    for _, r in final_df[["Study ID", "Study_Summary"]].iterrows():
        print(f"  {r['Study ID']}: {str(r['Study_Summary'])[:100]}")

    print("\n=== MS_Type distribution ===")
    print(final_df["MS_Type"].value_counts().head(15).to_string())

    print("\n=== Sample_Type distribution ===")
    print(final_df["Sample_Type"].value_counts().head(15).to_string())

    print("\n=== Units distribution ===")
    print(final_df["Units"].value_counts().head(15).to_string())

    print("\n=== Publications (first 5) ===")
    for _, r in final_df[["Study ID", "Publications"]].head(5).iterrows():
        print(f"  {r['Study ID']}: {str(r['Publications'])[:120]}")


if __name__ == "__main__":
    main()
