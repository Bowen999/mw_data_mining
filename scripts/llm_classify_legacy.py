"""
LLM-based classification of Metabolomics Workbench studies.

Uses deepseek-r1:8b via Ollama to classify each Study Title as:
  - Targeted  vs Untargeted  (Analysis Focus)
  - Metabolomics vs Lipidomics vs Other  (Study Type)

Run as a TEST on the first N rows only.
Set TEST_N = None to run on the full CSV (be patient — each call ~2–5 s).
"""

import sys
import re
import json
import time
import pandas as pd
import ollama                 # pip install ollama  (requires Ollama daemon running)
from tqdm import tqdm         # pip install tqdm

# Force unbuffered output so print lines appear immediately
import functools
print = functools.partial(print, flush=True)

# ─────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────
CSV_IN   = "/Users/bowen/Desktop/metabolomics_workbench/result/human_wm_lipid.csv"
CSV_OUT  = "/Users/bowen/Desktop/metabolomics_workbench/result/human_wm_lipid_classified.csv"

MODEL    = "deepseek-r1:8b"
TEST_N   = None          # set to None to run on everything

# ─────────────────────────────────────────────────
# PROMPT & PARSING
# ─────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert in metabolomics and lipidomics.
Classify the given study title and reply with ONLY a JSON object — no extra text, no markdown fences."""

USER_TEMPLATE = """Classify this study title:
"{title}"

Rules:
- "analysis_focus": "Targeted" if the study measures specific, pre-selected metabolites/lipids;
  "Untargeted" if it uses broad, discovery-based profiling; "Unknown" if unclear.
- "study_type": "Lipidomics" if the study specifically profiles lipids;
  "Metabolomics" if it profiles general metabolites; "Other" for other omics; "Unknown" if unclear.

Reply ONLY with valid JSON, example:
{{"analysis_focus": "Untargeted", "study_type": "Metabolomics"}}"""


def _extract_json(text: str) -> dict:
    """Pull the first {...} block from LLM output, handling <think> tags."""
    # Strip DeepSeek <think>...</think> reasoning blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Find first JSON object
    m = re.search(r"\{[^{}]+\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {"analysis_focus": "Unknown", "study_type": "Unknown"}


def classify_title(title: str, model: str = MODEL) -> dict:
    """Send one title to the LLM and return a classification dict."""
    try:
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": USER_TEMPLATE.format(title=title)},
            ],
            options={"temperature": 0.0},   # deterministic
        )
        raw = resp["message"]["content"]
        result = _extract_json(raw)
        # Canonicalise values
        result["analysis_focus"] = _canon_focus(result.get("analysis_focus", "Unknown"))
        result["study_type"]     = _canon_type(result.get("study_type",     "Unknown"))
        return result
    except Exception as exc:
        # Use tqdm.write so error messages don't break the progress bar formatting
        tqdm.write(f"    [ERROR] {exc}")
        return {"analysis_focus": "Unknown", "study_type": "Unknown"}


def _canon_focus(val: str) -> str:
    val = str(val).strip().lower()
    if "target" in val:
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


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────

def main():
    print(f"Loading CSV: {CSV_IN}")
    try:
        df_full = pd.read_csv(CSV_IN)
    except FileNotFoundError:
        print(f"✗ Cannot find input file: {CSV_IN}")
        return
        
    print(f"  Total rows: {len(df_full)}")

    # ── Subset for testing ─────────────────────────
    df = df_full.head(TEST_N).copy() if TEST_N else df_full.copy()
    print(f"  Running classification on {len(df)} rows (TEST_N={TEST_N})")

    # ── Check Ollama is reachable ──────────────────
    try:
        list_resp = ollama.list()
        # ollama >= 0.4 returns a ListResponse with .models list of Model objects
        available = [m.model for m in list_resp.models]
        if not any(MODEL in m for m in available):
            print(f"\n⚠  Model '{MODEL}' not found in Ollama.")
            print(f"   Available: {available}")
            print(f"   Pull it with:  ollama pull {MODEL}")
            return
        print(f"  Ollama model '{MODEL}' ready ✓\n")
    except Exception as e:
        print(f"\n✗ Cannot connect to Ollama: {e}")
        print("  Make sure Ollama is running:  ollama serve")
        return

    # ── Classify each title ────────────────────────
    results = []
    
    # Initialize the progress bar
    pbar = tqdm(df.iterrows(), total=len(df), desc="Classifying", unit="study")
    
    for i, (_, row) in enumerate(pbar, 1):
        title  = str(row.get("Study Title", ""))
        study_id = str(row.get("Study ID", ""))
        
        # Update the left side description with the current study ID
        pbar.set_description(f"ID: {study_id}")
        
        # Perform classification
        res = classify_title(title)
        
        # Update the right side stats with the resulting classification
        pbar.set_postfix(
            focus=res['analysis_focus'], 
            type=res['study_type']
        )
        
        results.append(res)

    # ── Merge back ────────────────────────────────
    df["Analysis_Focus_LLM"] = [r["analysis_focus"] for r in results]
    df["Study_Type_LLM"]     = [r["study_type"]     for r in results]

    # ── Save ──────────────────────────────────────
    df.to_csv(CSV_OUT, index=False)
    print(f"\nSaved {len(df)} classified rows → {CSV_OUT}")

    # ── Summary ───────────────────────────────────
    print("\n=== Analysis Focus Distribution ===")
    print(df["Analysis_Focus_LLM"].value_counts().to_string())

    print("\n=== Study Type Distribution ===")
    print(df["Study_Type_LLM"].value_counts().to_string())

    print("\n=== Cross-tab ===")
    print(pd.crosstab(df["Analysis_Focus_LLM"], df["Study_Type_LLM"]))


if __name__ == "__main__":
    main()