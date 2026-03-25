"""
peak_picking_pipeline.py
========================
For a given Metabolomics Workbench Study ID:
  1. Download the study design (Factors) via the MW REST API → factors.csv
  2. Scrape the download page to collect ALL archive links
  3. Filter non-raw files (.txt results, .pdf metadata, etc.)
  4. If multiple raw archives remain, use a local LLM (Ollama) to decide
     which ones to download — or return CND if it cannot decide
  5. Download the selected archive(s)
  6. Extract mzML / mzXML / mzdata.xml files from each archive
  7. Run peak_picking.py on each raw file → {sample}.csv
  8. Delete the raw source files after successful peak picking
  9. Save everything to  results/peaks/{STUDY_ID}/

Archive selection logic
-----------------------
  • Exact-match rules (applied before LLM, case-insensitive filename):
      - Skip:  *_Results.txt, *_neutralmasses.txt, *.pdf, *metadata*
      - Prefer: filenames containing "mzml" or "mzxml" over "rawdata" or "raw"
  • If exactly 1 archive survives rule-based filtering → use it directly
  • If 2+ archives remain → query the local LLM (deepseek-r1:8b by default)
      - LLM selects a subset to download (may return all if pos+neg etc.)
      - If LLM outputs CND → pipeline aborts with a clear message
  • If 0 archives → CND

Usage:
  python peak_picking_pipeline.py ST001689
  python peak_picking_pipeline.py ST002400 --max-files 3 --simple
  python peak_picking_pipeline.py ST001350 --model llama3:8b

Requirements:
  pip install requests beautifulsoup4 py7zr tqdm ollama
  peak_picking.py must live in the same directory (or be on PATH).
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────

BASE_URL    = "https://www.metabolomicsworkbench.org"
REST_URL    = f"{BASE_URL}/rest/study/study_id/{{sid}}/factors"
DETAIL_URL  = f"{BASE_URL}/data/DRCCStudySummary.php?Mode=SetupRawDataDownload&StudyID={{sid}}"
ARCHIVE_URL = f"{BASE_URL}/studydownload/{{fname}}"
ARCHIVE_CONTENTS_URL = f"{BASE_URL}/data/show_archive_contents.php?STUDY_ID={{sid}}"

# Extensions accepted by peak_picking.py
SUPPORTED_EXTS = {".mzml", ".mzxml", ".mzdata", ".mzdata.xml"}

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

PEAK_PICKING_SCRIPT = Path(__file__).parent / "peak_picking.py"
DEFAULT_LLM_MODEL   = "deepseek-r1:8b"

# ─────────────────────────────────────────────────────────────
# PIPELINE LOGGER
# ─────────────────────────────────────────────────────────────

class PipelineLogger:
    """
    Writes a structured pipeline.log inside the study output directory.

    Log format
    ──────────
    ════════════════════════════════════════
    Peak Picking Pipeline  |  ST001689
    Mode   : FeatureFinderMetabo
    Run at : 2024-03-25 10:30:00
    ════════════════════════════════════════

    [10:30:01] FILE 1/88 ── sample_001.mzML
      Input  : .../raw/sample_001.mzML  (15.2 MB)
      Output : .../peaks/sample_001.csv
      ─── subprocess output ──────────────
      Processing: .../raw/sample_001.mzML
      Loaded 1234 spectra
      MS1: 456  MS2: 778
      Detected 892 features
      Results saved to .../peaks/sample_001.csv
      ────────────────────────────────────
      Status  : OK | Features: 892 | 44.2 s
      Deleted : sample_001.mzML

    ════════════════════════════════════════
    SUMMARY
      Files    : 88 total  |  85 OK  |  3 FAILED
      Features : 78,432 total
      Duration : 1h 02m 15s
    ════════════════════════════════════════
    """

    _SEP  = "═" * 64
    _DASH = "─" * 44

    def __init__(self, log_path: Path, study_id: str, mode: str):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._f   = open(log_path, "a", encoding="utf-8", buffering=1)
        self._t0  = time.monotonic()
        self._now = lambda: datetime.datetime.now().strftime("%H:%M:%S")
        self._write(
            f"\n{self._SEP}\n"
            f"Peak Picking Pipeline  |  {study_id}\n"
            f"Mode   : {mode}\n"
            f"Run at : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"{self._SEP}\n"
        )

    # ── internal ─────────────────────────────────────────────
    def _write(self, text: str):
        self._f.write(text)
        self._f.flush()

    # ── public API ────────────────────────────────────────────
    def file_start(self, idx: int, total: int,
                   raw_path: Path, csv_path: Path):
        size_mb = raw_path.stat().st_size / 1e6 if raw_path.exists() else 0
        self._write(
            f"\n[{self._now()}] FILE {idx}/{total} ── {raw_path.name}\n"
            f"  Input  : {raw_path}  ({size_mb:.1f} MB)\n"
            f"  Output : {csv_path}\n"
        )

    def subprocess_output(self, stdout: str, stderr: str):
        self._write(f"  {self._DASH}\n")
        for line in (stdout or "").splitlines():
            self._write(f"  {line}\n")
        if stderr and stderr.strip():
            self._write(f"  ── stderr {'─'*27}\n")
            for line in stderr.splitlines():
                self._write(f"  [ERR] {line}\n")
        self._write(f"  {self._DASH}\n")

    def file_result(self, status: str, features: int,
                    duration_s: float, deleted: str | None = None):
        icon   = "✓" if status == "OK" else "✗"
        line   = (f"  [{self._now()}] {icon} {status} | "
                  f"Features: {features} | {duration_s:.1f} s\n")
        if deleted:
            line += f"  Deleted : {deleted}\n"
        self._write(line)

    def summary(self, total: int, success: int, failed: int,
                total_features: int):
        elapsed = time.monotonic() - self._t0
        h, rem  = divmod(int(elapsed), 3600)
        m, s    = divmod(rem, 60)
        dur_str = (f"{h}h {m:02d}m {s:02d}s" if h
                   else f"{m}m {s:02d}s" if m else f"{s}s")
        self._write(
            f"\n{self._SEP}\n"
            f"SUMMARY\n"
            f"  Files    : {total} total  |  {success} OK  |  {failed} FAILED\n"
            f"  Features : {total_features:,} total\n"
            f"  Duration : {dur_str}\n"
            f"{self._SEP}\n"
        )

    def close(self):
        self._f.close()


# ─────────────────────────────────────────────────────────────
# STEP 1 — STUDY DESIGN (FACTORS)
# ─────────────────────────────────────────────────────────────

def fetch_factors(study_id: str, out_dir: Path) -> Path | None:
    """Download study factors from the MW REST API and save as factors.csv."""
    url = REST_URL.format(sid=study_id)
    print(f"  Fetching factors: {url}")
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"  ✗ Factors fetch failed: {exc}")
        return None

    if not data:
        print("  ⚠  No factors returned (study may have none).")
        return None

    import pandas as pd
    rows = list(data.values()) if isinstance(data, dict) else data
    df   = pd.DataFrame(rows)
    out_path = out_dir / "factors.csv"
    df.to_csv(out_path, index=False)
    print(f"  ✓ Factors saved → {out_path}  ({len(df)} rows)")
    return out_path


# ─────────────────────────────────────────────────────────────
# STEP 2 — COLLECT & SELECT ARCHIVES
# ─────────────────────────────────────────────────────────────

def find_all_archive_filenames(study_id: str) -> list[str]:
    """
    Scrape the SetupRawDataDownload page and return ALL /studydownload/ links
    as bare filenames.
    """
    url = DETAIL_URL.format(sid=study_id)
    print(f"  Scanning download page: {url}")
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
    except Exception as exc:
        print(f"  ✗ Cannot fetch download page: {exc}")
        return []

    found = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/studydownload/" in href:
            fname = href.split("/studydownload/")[-1].strip()
            if fname:
                found.append(fname)

    print(f"  Found {len(found)} archive link(s): {found}")
    return found


# ── Rule-based pre-filter ────────────────────────────────────

# Patterns that indicate a file is clearly NOT raw instrument data
_SKIP_PATTERNS = [
    re.compile(r"_Results(?:_neutralmasses)?\.txt$", re.IGNORECASE),
    re.compile(r"\.pdf$", re.IGNORECASE),
    re.compile(r"metadata", re.IGNORECASE),
    re.compile(r"\.txt$", re.IGNORECASE),   # any plain-text file
]

# Patterns that strongly suggest open-format MS data (preferred)
_PREFER_OPEN = re.compile(r"mzml|mzxml|mzdata", re.IGNORECASE)

# Patterns that suggest vendor/raw formats (lower priority vs open).
# Note: underscore is a word char, so \braw\b won't match _raw. — use lookarounds.
_VENDOR_RAW  = re.compile(
    r"rawdata|(?<![a-z])raw(?![a-z])|\.wiff|[._-]d\.zip|\.raw\.zip",
    re.IGNORECASE,
)


def _is_skippable(fname: str) -> bool:
    return any(p.search(fname) for p in _SKIP_PATTERNS)


def rule_based_filter(archives: list[str]) -> list[str]:
    """
    Apply deterministic rules to remove obviously non-raw archives.
    Then, if a mix of open-format and vendor-only archives exists,
    prefer the open-format ones.

    Returns the filtered list (may still have 0, 1, or many entries).
    """
    # 1. Drop plain-text / PDF / metadata files
    candidates = [f for f in archives if not _is_skippable(f)]

    if not candidates:
        return []

    # 2. If some candidates explicitly advertise open formats, prefer them
    open_fmt  = [f for f in candidates if _PREFER_OPEN.search(f)]
    vendor    = [f for f in candidates if _VENDOR_RAW.search(f)
                 and not _PREFER_OPEN.search(f)]
    remainder = [f for f in candidates if f not in open_fmt and f not in vendor]

    # If we have explicit open-format archives, discard pure-vendor ones
    if open_fmt:
        preferred = open_fmt + remainder   # keep remainder (ambiguous names)
        if len(preferred) < len(candidates):
            dropped = [f for f in vendor if f not in preferred]
            print(f"  ↳ Rule: dropping vendor-format archive(s): {dropped}")
        return preferred

    return candidates   # no clear winner → return all non-skipped


# ── LLM-based selection ──────────────────────────────────────

_LLM_SYSTEM = (
    "You are an expert in mass spectrometry data formats and metabolomics pipelines. "
    "Select which archives to download for mzML peak-picking. "
    "Reply ONLY with valid JSON — no extra text, no markdown."
)

_LLM_USER = """A metabolomics peak-picking pipeline needs to process mzML, mzXML, or mzdata.xml files.

Study ID: {study_id}
Available archive files: {archive_list}

Rules:
- INCLUDE archives likely to contain mzML, mzXML, or mzdata.xml files.
- EXCLUDE archives with vendor-only formats not convertible by the pipeline
  (e.g. Thermo .raw inside a zip, Agilent .d, Waters .raw).
- If archives represent different ion modes (positive/negative, pos/neg),
  INCLUDE ALL of them — both polarities are needed.
- If one archive has open-format data (mzML/mzXML) and another has vendor-raw data
  covering the same samples, prefer the open-format one.
- If you genuinely cannot determine which archives contain the right data, output CND.

Output ONLY a JSON object in one of these two forms:
{{"selected": ["filename1.zip", "filename2.zip"]}}
{{"selected": "CND"}}"""


def select_archives_with_llm(
    archives: list[str],
    study_id: str,
    model: str = DEFAULT_LLM_MODEL,
) -> list[str] | str:
    """
    Ask the local LLM to choose which archives to download.

    Returns:
      list[str] — filenames to download
      "CND"     — cannot determine; pipeline should abort
    """
    prompt = _LLM_USER.format(
        study_id=study_id,
        archive_list=json.dumps(archives),
    )
    print(f"  Querying LLM ({model}) to select archives…")
    try:
        import ollama
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": _LLM_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
            options={"temperature": 0.0},
        )
        raw = resp["message"]["content"]
    except Exception as exc:
        print(f"  ✗ LLM call failed: {exc}")
        print("    Make sure Ollama is running and the model is pulled.")
        return "CND"

    # Strip <think> tags from reasoning models (deepseek-r1)
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    # Extract first {...} JSON block
    m = re.search(r"\{[^{}]+\}", raw, re.DOTALL)
    if not m:
        print(f"  ✗ LLM returned no JSON block. Raw output:\n{raw[:300]}")
        return "CND"

    try:
        parsed = json.loads(m.group())
    except json.JSONDecodeError as exc:
        print(f"  ✗ JSON parse error: {exc}. Raw:\n{raw[:300]}")
        return "CND"

    selected = parsed.get("selected", "CND")

    if selected == "CND" or not selected:
        print("  LLM decision: CND — cannot determine which archives contain mzML.")
        return "CND"

    # Validate that returned filenames are in our candidate list
    if isinstance(selected, list):
        valid = [f for f in selected if f in archives]
        unknown = [f for f in selected if f not in archives]
        if unknown:
            print(f"  ⚠  LLM returned unknown filenames (ignored): {unknown}")
        if not valid:
            print("  ✗ LLM returned no valid filenames from the candidate list.")
            return "CND"
        print(f"  LLM selected: {valid}")
        return valid

    print(f"  ✗ Unexpected LLM 'selected' value: {selected!r}")
    return "CND"


def resolve_archives(
    study_id: str,
    model: str = DEFAULT_LLM_MODEL,
) -> list[str] | str:
    """
    Full archive-selection logic:
      1. Collect all /studydownload/ links
      2. Rule-based filter (remove .txt/.pdf/metadata, prefer open formats)
      3. If 0 → CND
         If 1 → use directly
         If 2+ → LLM selects
    Returns a list of filenames to download, or the string "CND".
    """
    all_archives = find_all_archive_filenames(study_id)
    if not all_archives:
        print("  ✗ No /studydownload/ links found. CND.")
        return "CND"

    candidates = rule_based_filter(all_archives)
    print(f"  After rule filter: {len(candidates)} candidate(s): {candidates}")

    if not candidates:
        print("  ✗ All archives were filtered out as non-raw. CND.")
        return "CND"

    if len(candidates) == 1:
        print(f"  ✓ Single archive selected by rules: {candidates[0]}")
        return candidates

    # Multiple candidates → ask the LLM
    print(f"  Multiple archives ({len(candidates)}) — deferring to LLM…")
    return select_archives_with_llm(candidates, study_id, model)


# ─────────────────────────────────────────────────────────────
# STEP 3 — DOWNLOAD ARCHIVES
# ─────────────────────────────────────────────────────────────

def download_archive(archive_name: str, out_dir: Path) -> Path | None:
    """
    Stream-download one archive to out_dir with a tqdm progress bar.
    Skips download if the file already exists.
    Returns the local Path, or None on error.
    """
    url       = ARCHIVE_URL.format(fname=archive_name)
    dest_path = out_dir / archive_name

    if dest_path.exists():
        print(f"  Already downloaded: {dest_path.name}")
        return dest_path

    print(f"  Downloading: {url}")
    try:
        with requests.get(url, headers=HTTP_HEADERS, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", 0)) or None
            with open(dest_path, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True,
                desc=f"  {archive_name[:55]}", leave=False,
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    pbar.update(len(chunk))
        print(f"  ✓ Downloaded → {dest_path.name}  ({dest_path.stat().st_size / 1e6:.1f} MB)")
        return dest_path
    except Exception as exc:
        print(f"  ✗ Download failed: {exc}")
        if dest_path.exists():
            dest_path.unlink()
        return None


# ─────────────────────────────────────────────────────────────
# STEP 4 — EXTRACT RAW FILES
# ─────────────────────────────────────────────────────────────

def _is_raw_file(path_str: str) -> bool:
    """Return True if this path is a supported raw MS data file."""
    lower = path_str.lower()
    if lower.endswith(".mzdata.xml"):
        return True
    return Path(lower).suffix in {".mzml", ".mzxml", ".mzdata"}


def _flatten_extracted(extract_dir: Path, member_path: str) -> Path:
    """
    Return the actual path of an extracted member.
    zipfile.extract and py7zr both preserve directory structure, so
    the extracted path is extract_dir / member_path.
    """
    return extract_dir / member_path


def extract_raw_files(
    archive_path: Path,
    extract_dir: Path,
    max_files: int | None = None,
) -> list[Path]:
    """
    Extract only the supported raw MS files from a .7z or .zip archive.

    For .zip archives that contain ONLY raw-format files (e.g. a dedicated
    mzML.zip), ALL files are extracted (since _is_raw_file covers them all).
    For mixed archives, only the supported extensions are extracted.

    Returns a flat list of extracted file Paths.
    """
    extract_dir.mkdir(parents=True, exist_ok=True)
    suffix    = archive_path.suffix.lower()
    extracted = []

    if suffix == ".7z":
        try:
            import py7zr
        except ImportError:
            print("  ✗ py7zr not installed. Run: pip install py7zr")
            return []

        with py7zr.SevenZipFile(archive_path, mode="r") as z:
            all_names  = z.getnames()
            raw_names  = [n for n in all_names if _is_raw_file(n)]
            if not raw_names:
                print(f"  ⚠  No supported raw files found inside {archive_path.name}")
                print(f"     First 5 entries: {all_names[:5]}")
                return []
            if max_files:
                raw_names = raw_names[:max_files]
            print(f"  Extracting {len(raw_names)}/{len(all_names)} raw file(s) from 7z…")
            for name in tqdm(raw_names, desc="  Extracting", unit="file"):
                z.extract(path=extract_dir, targets=[name])
                p = _flatten_extracted(extract_dir, name)
                if p.exists():
                    extracted.append(p)

    elif suffix == ".zip":
        with zipfile.ZipFile(archive_path) as z:
            all_names = z.namelist()
            # Separate directories from files
            file_names = [n for n in all_names if not n.endswith("/")]
            raw_names  = [n for n in file_names if _is_raw_file(n)]

            if not raw_names:
                # Archive might be a fully-open-format archive where all files
                # are e.g. .mzML but with unusual naming → fall back to all files
                print(f"  ⚠  No supported extensions found in {archive_path.name}.")
                print(f"     Total files: {len(file_names)}. "
                      f"First 5: {file_names[:5]}")
                return []

            if max_files:
                raw_names = raw_names[:max_files]
            print(f"  Extracting {len(raw_names)}/{len(file_names)} raw file(s) from zip…")
            for name in tqdm(raw_names, desc="  Extracting", unit="file"):
                z.extract(name, path=extract_dir)
                p = _flatten_extracted(extract_dir, name)
                if p.exists():
                    extracted.append(p)

    else:
        print(f"  ✗ Unsupported archive format: {suffix}  (expected .7z or .zip)")

    print(f"  Extracted {len(extracted)} file(s) → {extract_dir}")
    return extracted


# ─────────────────────────────────────────────────────────────
# STEP 5 — RUN PEAK PICKING
# ─────────────────────────────────────────────────────────────

def _csv_feature_count(csv_path: Path) -> int:
    """Return the number of data rows in a peak CSV (0 if unreadable)."""
    try:
        with open(csv_path, encoding="utf-8") as f:
            # subtract 1 for the header line
            return max(0, sum(1 for _ in f) - 1)
    except Exception:
        return 0


def run_peak_picking(
    raw_path: Path,
    out_dir: Path,
    idx: int = 0,
    total: int = 0,
    use_simple: bool = False,
    mz_tol: float = 10.0,
    rt_tol: float = 30.0,
    intensity_thresh: float = 1000.0,
    logger: "PipelineLogger | None" = None,
) -> Path | None:
    """
    Call peak_picking.py for a single raw file.
    • Output CSV   → out_dir/{stem}.csv
    • Log file     → written via *logger* if provided
    • mzML deleted → by the caller (run_pipeline) on success

    Returns the output CSV path on success, None on failure.
    """
    stem = raw_path.name
    for ext in (".mzdata.xml", ".mzxml", ".mzml", ".mzdata"):
        if stem.lower().endswith(ext):
            stem = stem[: len(stem) - len(ext)]
            break
    csv_out = out_dir / f"{stem}.csv"

    if csv_out.exists():
        n = _csv_feature_count(csv_out)
        print(f"    ↩  Already processed → {csv_out.name} ({n} features)")
        if logger:
            logger.file_start(idx, total, raw_path, csv_out)
            logger.subprocess_output("(skipped — output already exists)", "")
            logger.file_result("SKIP", n, 0.0)
        return csv_out

    cmd = [
        sys.executable, str(PEAK_PICKING_SCRIPT),
        str(raw_path), str(csv_out),
        "--mz-tolerance",        str(mz_tol),
        "--rt-tolerance",        str(rt_tol),
        "--intensity-threshold", str(intensity_thresh),
    ]
    if use_simple:
        cmd.append("--simple")

    label = f"{raw_path.name}  [{idx}/{total}]" if total else raw_path.name
    print(f"    ▶  {label}")
    if logger:
        logger.file_start(idx, total, raw_path, csv_out)

    t_start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600
        )
        duration = time.monotonic() - t_start

        if logger:
            logger.subprocess_output(proc.stdout, proc.stderr)

        if proc.returncode == 0:
            n = _csv_feature_count(csv_out)
            print(f"    ✓  Done → {csv_out.name}  ({n} features, {duration:.1f} s)")
            if logger:
                logger.file_result("OK", n, duration)
            return csv_out
        else:
            print(f"    ✗  peak_picking.py exited {proc.returncode}  ({duration:.1f} s)")
            # Show the last few stderr lines on console
            if proc.stderr:
                for line in proc.stderr.splitlines()[-5:]:
                    print(f"       {line}")
            if logger:
                logger.file_result(f"FAILED (exit {proc.returncode})", 0, duration)
            return None

    except subprocess.TimeoutExpired:
        duration = time.monotonic() - t_start
        print(f"    ✗  Timed out (>{600} s)")
        if logger:
            logger.subprocess_output("(process timed out)", "")
            logger.file_result("TIMEOUT", 0, duration)
        return None
    except Exception as exc:
        duration = time.monotonic() - t_start
        print(f"    ✗  Unexpected error: {exc}")
        if logger:
            logger.subprocess_output("", str(exc))
            logger.file_result(f"ERROR: {exc}", 0, duration)
        return None


# ─────────────────────────────────────────────────────────────
# STEP 6 — CLEANUP
# ─────────────────────────────────────────────────────────────

def delete_file(path: Path, label: str = "source"):
    try:
        path.unlink()
        print(f"    🗑  Deleted {label}: {path.name}")
    except Exception as exc:
        print(f"    ⚠  Could not delete {path.name}: {exc}")


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────

def run_pipeline(
    study_id: str,
    base_out_dir: str | Path,
    max_files: int | None,
    use_simple: bool,
    mz_tol: float,
    rt_tol: float,
    intensity_thresh: float,
    keep_archive: bool,
    model: str,
):
    """Execute the full download → peak-pick → cleanup pipeline."""

    study_id  = study_id.strip().upper()
    out_dir   = Path(base_out_dir) / study_id
    peaks_dir = out_dir / "peaks"
    raw_dir   = out_dir / "raw"

    for d in (out_dir, peaks_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    mode_str = "SimplePickPeak" if use_simple else "FeatureFinderMetabo"
    log_path = out_dir / "pipeline.log"

    print(f"\n{'='*60}")
    print(f"  Study ID : {study_id}")
    print(f"  Output   : {out_dir}")
    print(f"  Mode     : {mode_str}")
    print(f"  Log      : {log_path}")
    print(f"{'='*60}")

    logger = PipelineLogger(log_path, study_id, mode_str)

    try:
        # ── 1. Study design ──────────────────────────────────────
        print("\n[1/5] Downloading study design (Factors)…")
        fetch_factors(study_id, out_dir)

        # ── 2. Resolve which archives to download ────────────────
        print("\n[2/5] Resolving archives to download…")
        selected = resolve_archives(study_id, model=model)

        if selected == "CND":
            print("\n  ✗ CND — Cannot Determine which archive(s) contain mzML data.")
            print("    Please inspect the study page manually:")
            print(f"    {DETAIL_URL.format(sid=study_id)}")
            logger.summary(0, 0, 0, 0)
            return "CND"

        print(f"\n  → Will download {len(selected)} archive(s): {selected}")

        # ── 3. Download + extract each archive ───────────────────
        print("\n[3/5] Downloading and extracting archives…")
        all_raw_files: list[Path] = []
        archive_paths: list[Path] = []

        for archive_name in selected:
            print(f"\n  Archive: {archive_name}")
            archive_path = download_archive(archive_name, raw_dir)
            if archive_path is None:
                print(f"  ⚠  Skipping {archive_name} (download failed)")
                continue
            archive_paths.append(archive_path)

            remaining = (max_files - len(all_raw_files)) if max_files else None
            raw_files = extract_raw_files(archive_path, raw_dir, max_files=remaining)
            all_raw_files.extend(raw_files)

            if max_files and len(all_raw_files) >= max_files:
                print(f"  Reached --max-files {max_files} limit.")
                break

        if not all_raw_files:
            print("\n  ✗ No raw files extracted from any archive. Aborting.")
            logger.summary(0, 0, 0, 0)
            return

        # ── 4. Ready ─────────────────────────────────────────────
        n_files = len(all_raw_files)
        print(f"\n[4/5] {n_files} raw file(s) ready for peak picking…")

        # ── 5. Peak picking — one mzML → one CSV, delete after ───
        print(f"\n[5/5] Running peak picking ({mode_str})…")
        success_count  = 0
        failed_count   = 0
        total_features = 0

        for file_idx, raw_file in enumerate(all_raw_files, start=1):
            csv_out = run_peak_picking(
                raw_file, peaks_dir,
                idx=file_idx, total=n_files,
                use_simple=use_simple,
                mz_tol=mz_tol,
                rt_tol=rt_tol,
                intensity_thresh=intensity_thresh,
                logger=logger,
            )
            if csv_out is not None:
                success_count  += 1
                total_features += _csv_feature_count(csv_out)
                # Delete mzML immediately after successful conversion
                deleted_name = raw_file.name
                delete_file(raw_file, label="raw")
                # update the last log entry with the deleted filename
                logger._write(f"  Deleted : {deleted_name}\n")
            else:
                failed_count += 1
                print(f"    ⚠  Keeping {raw_file.name} (peak picking failed)")

        # ── Clean up empty raw subdirectories ──────────────────
        for d in sorted(raw_dir.rglob("*"), reverse=True):
            if d.is_dir():
                try:
                    d.rmdir()
                except OSError:
                    pass

        # ── Clean up archives ───────────────────────────────────
        if not keep_archive:
            for archive_path in archive_paths:
                if archive_path.exists():
                    delete_file(archive_path, label="archive")

        # ── Log summary ─────────────────────────────────────────
        logger.summary(n_files, success_count, failed_count, total_features)

        # ── Console summary ─────────────────────────────────────
        peak_csvs = sorted(peaks_dir.glob("*.csv"))
        print(f"\n{'='*60}")
        print(f"  DONE — {success_count}/{n_files} files peak-picked"
              f"  ({total_features:,} total features)")
        print(f"  Factors   : {out_dir / 'factors.csv'}")
        print(f"  Peak CSVs : {peaks_dir}/")
        for p in peak_csvs[:5]:
            print(f"    {p.name}")
        if len(peak_csvs) > 5:
            print(f"    … and {len(peak_csvs) - 5} more")
        print(f"  Log       : {log_path}")
        print(f"{'='*60}\n")

        return success_count

    finally:
        logger.close()


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Download and peak-pick raw MS data for a Metabolomics Workbench study.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("study_id",
                   help="Metabolomics Workbench Study ID, e.g. ST001689")
    p.add_argument("--out-dir", default="results/peaks",
                   help="Base output directory (a subfolder per study is created). "
                        "Default: results/peaks")
    p.add_argument("--max-files", type=int, default=None,
                   help="Maximum total raw files to extract across all archives. "
                        "Useful for quick tests. Default: all")
    p.add_argument("--simple", action="store_true",
                   help="Use simple peak picking instead of FeatureFinderMetabo")
    p.add_argument("--mz-tolerance",        type=float, default=10.0,
                   help="m/z tolerance in ppm for MS2 matching (default: 10)")
    p.add_argument("--rt-tolerance",        type=float, default=30.0,
                   help="RT tolerance in seconds for MS2 matching (default: 30)")
    p.add_argument("--intensity-threshold", type=float, default=1000.0,
                   help="Minimum intensity threshold (default: 1000)")
    p.add_argument("--keep-archive", action="store_true",
                   help="Keep downloaded archives after extraction (default: delete)")
    p.add_argument("--model", "-m", default=DEFAULT_LLM_MODEL,
                   help=f"Ollama model for multi-archive selection "
                        f"(default: {DEFAULT_LLM_MODEL})")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_pipeline(
        study_id         = args.study_id,
        base_out_dir     = args.out_dir,
        max_files        = args.max_files,
        use_simple       = args.simple,
        mz_tol           = args.mz_tolerance,
        rt_tol           = args.rt_tolerance,
        intensity_thresh = args.intensity_threshold,
        keep_archive     = args.keep_archive,
        model            = args.model,
    )
    if result == "CND":
        sys.exit(2)   # distinct exit code so callers can detect CND
