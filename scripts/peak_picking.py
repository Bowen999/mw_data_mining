#!/usr/bin/env python3
"""
Metabolomics Peak Picking Script
================================
Input: mzML file
Output: CSV file with peak information and MS/MS data

MS2 data format in output: [[mz, int], [mz, int], ...]
"""

import argparse
import csv
import json
from pathlib import Path

try:
    import pyopenms as oms
except ImportError:
    print("pyopenms not found. Install with: pip install pyopenms")
    exit(1)

import numpy as np


def load_mzml(filepath: str) -> oms.MSExperiment:
    """Load mzML file into MSExperiment object."""
    exp = oms.MSExperiment()
    oms.MzMLFile().load(filepath, exp)
    return exp


def pick_peaks_centroid(exp: oms.MSExperiment) -> oms.MSExperiment:
    """
    Apply peak picking if data is in profile mode.
    Returns centroided data.
    """
    # Check if already centroided
    if exp.size() > 0:
        spec = exp[0]
        if spec.getType() == oms.SpectrumSettings.SpectrumType.CENTROID:
            print("Data is already centroided.")
            return exp
    
    # Apply peak picking
    print("Applying peak picking to profile data...")
    picker = oms.PeakPickerHiRes()
    picker_params = picker.getParameters()
    picker_params.setValue("signal_to_noise", 1.0)
    picker.setParameters(picker_params)
    
    exp_picked = oms.MSExperiment()
    picker.pickExperiment(exp, exp_picked)
    
    return exp_picked


def detect_features(exp: oms.MSExperiment) -> oms.FeatureMap:
    """
    Detect features (peaks) using FeatureFinderMetabo algorithm.
    """
    print("Detecting features...")
    
    # Ensure spectra are sorted
    exp.sortSpectra(True)
    
    # Mass trace detection
    mass_traces = []
    mtd = oms.MassTraceDetection()
    mtd_params = mtd.getParameters()
    mtd_params.setValue("mass_error_ppm", 10.0)
    mtd_params.setValue("noise_threshold_int", 1000.0)
    mtd_params.setValue("reestimate_mt_sd", "true")
    mtd.setParameters(mtd_params)
    mtd.run(exp, mass_traces, 0)
    
    print(f"Found {len(mass_traces)} mass traces")
    
    # Elution peak detection
    mass_traces_split = []
    mass_traces_final = []
    epd = oms.ElutionPeakDetection()
    epd_params = epd.getParameters()
    epd_params.setValue("width_filtering", "fixed")
    epd.setParameters(epd_params)
    epd.detectPeaks(mass_traces, mass_traces_split)
    
    if len(mass_traces_split) > 0:
        epd.filterByPeakWidth(mass_traces_split, mass_traces_final)
    else:
        mass_traces_final = mass_traces_split
    
    print(f"After elution peak detection: {len(mass_traces_final)} mass traces")
    
    # Feature finding
    feature_map = oms.FeatureMap()
    feat_chrom = []
    ffm = oms.FeatureFindingMetabo()
    ffm_params = ffm.getParameters()
    # "realistic" enables isotope-pattern quality scoring so
    # feature.getOverallQuality() returns a meaningful 0–1 value.
    # ("none" hard-codes quality=0 for every feature.)
    ffm_params.setValue("isotope_filtering_model", "realistic")
    ffm_params.setValue("remove_single_traces", "false")
    ffm_params.setValue("mz_scoring_by_elements", "false")
    ffm_params.setValue("report_convex_hulls", "true")
    ffm.setParameters(ffm_params)
    ffm.run(mass_traces_final, feature_map, feat_chrom)
    
    print(f"Detected {feature_map.size()} features")
    
    return feature_map


def extract_ms2_spectra(exp: oms.MSExperiment) -> list:
    """
    Extract all MS2 spectra from the experiment.
    Returns list of dicts with precursor info and spectrum data.
    """
    ms2_list = []
    
    for spec in exp:
        if spec.getMSLevel() == 2:
            precursors = spec.getPrecursors()
            if len(precursors) > 0:
                prec_mz = precursors[0].getMZ()
                prec_rt = spec.getRT()
                
                # Get peaks
                mz_array, int_array = spec.get_peaks()
                peaks = [[float(mz), float(intensity)] 
                        for mz, intensity in zip(mz_array, int_array)]
                
                ms2_list.append({
                    'precursor_mz': prec_mz,
                    'rt': prec_rt,
                    'peaks': peaks
                })
    
    return ms2_list


def match_ms2_to_features(feature_map: oms.FeatureMap, 
                          ms2_list: list,
                          mz_tolerance_ppm: float = 10.0,
                          rt_tolerance: float = 30.0) -> dict:
    """
    Match MS2 spectra to detected features based on precursor m/z and RT.
    
    Args:
        feature_map: Detected features
        ms2_list: List of MS2 spectra info
        mz_tolerance_ppm: m/z tolerance in ppm
        rt_tolerance: RT tolerance in seconds
    
    Returns:
        Dict mapping feature index to list of MS2 peaks
    """
    feature_ms2 = {}
    
    for i, feature in enumerate(feature_map):
        feat_mz = feature.getMZ()
        feat_rt = feature.getRT()
        
        matched_ms2 = []
        
        for ms2 in ms2_list:
            prec_mz = ms2['precursor_mz']
            ms2_rt = ms2['rt']
            
            # Calculate ppm difference
            ppm_diff = abs(feat_mz - prec_mz) / feat_mz * 1e6
            rt_diff = abs(feat_rt - ms2_rt)
            
            if ppm_diff <= mz_tolerance_ppm and rt_diff <= rt_tolerance:
                matched_ms2.extend(ms2['peaks'])
        
        # Remove duplicates and sort by m/z
        if matched_ms2:
            # Convert to set of tuples for deduplication
            unique_peaks = list(set(tuple(p) for p in matched_ms2))
            unique_peaks.sort(key=lambda x: x[0])
            matched_ms2 = [list(p) for p in unique_peaks]
        
        feature_ms2[i] = matched_ms2
    
    return feature_ms2


def simple_peak_picking(exp: oms.MSExperiment, 
                        intensity_threshold: float = 1000.0,
                        mz_tolerance_ppm: float = 10.0) -> list:
    """
    Simple peak picking approach when FeatureFinderMetabo fails.
    Groups peaks across MS1 scans by m/z.
    """
    print("Using simple peak picking approach...")
    
    all_peaks = []
    
    # Collect all MS1 peaks
    for spec in exp:
        if spec.getMSLevel() == 1:
            rt = spec.getRT()
            mz_array, int_array = spec.get_peaks()
            
            for mz, intensity in zip(mz_array, int_array):
                if intensity >= intensity_threshold:
                    all_peaks.append({
                        'mz': float(mz),
                        'rt': float(rt),
                        'intensity': float(intensity)
                    })
    
    if not all_peaks:
        return []
    
    # Sort by m/z
    all_peaks.sort(key=lambda x: x['mz'])
    
    # Group peaks by m/z (simple clustering)
    features = []
    used = set()
    
    for i, peak in enumerate(all_peaks):
        if i in used:
            continue
        
        group = [peak]
        used.add(i)
        
        for j in range(i + 1, len(all_peaks)):
            if j in used:
                continue
            
            other = all_peaks[j]
            ppm_diff = abs(peak['mz'] - other['mz']) / peak['mz'] * 1e6
            
            if ppm_diff <= mz_tolerance_ppm:
                group.append(other)
                used.add(j)
            elif other['mz'] > peak['mz'] * (1 + mz_tolerance_ppm / 1e6):
                break
        
        # Create feature from group
        mzs = [p['mz'] for p in group]
        rts = [p['rt'] for p in group]
        intensities = [p['intensity'] for p in group]
        
        features.append({
            'mz': np.mean(mzs),
            'rt': np.mean(rts),
            'rt_start': min(rts),
            'rt_end': max(rts),
            'intensity': max(intensities),
            'intensity_sum': sum(intensities),
            'num_peaks': len(group)
        })
    
    print(f"Simple peak picking found {len(features)} features")
    return features


def features_to_csv(feature_map: oms.FeatureMap,
                    feature_ms2: dict,
                    output_path: str,
                    simple_features: list = None):
    """
    Export features and MS2 data to CSV file.

    charge notes
    ────────────
    • FeatureFinderMetabo (FFM) does NOT perform charge-state deconvolution;
      charge is always 0 ("unassigned").  For typical untargeted metabolomics /
      lipidomics ions are singly charged ([M+H]⁺ / [M-H]⁻), so charge=1 may
      be assumed downstream unless a dedicated deisotoping step is run.
    • Simple peak picking also cannot determine charge → charge=0.

    quality notes
    ─────────────
    • FFM quality (0–1): isotope-pattern fit score from FeatureFindingMetabo
      with isotope_filtering_model="realistic".  Higher = better isotope fit.
    • Simple quality (0–1): peak-persistence score = num_contributing_scans / 10,
      capped at 1.0.  Reflects how many MS1 scans confirmed the feature; features
      seen in only 1 scan score low (likely noise).
    """
    print(f"Writing results to {output_path}...")

    with open(output_path, 'w', newline='') as f:
        # Use QUOTE_NONNUMERIC to properly quote MS2 fields containing commas
        writer = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)

        header = [
            'feature_id',
            'precursor_mz',
            'rt',
            'rt_start',
            'rt_end',
            'intensity',
            'charge',       # 0 = unassigned (see docstring)
            'quality',      # 0–1 score (see docstring)
            'MS2'
        ]
        writer.writerow(header)

        if simple_features:
            # ── Simple peak picking path ──────────────────────────────
            for i, feat in enumerate(simple_features):
                ms2_data = feature_ms2.get(i, [])
                ms2_str  = json.dumps(ms2_data) if ms2_data else "[]"

                # Peak-persistence quality: how many MS1 scans contributed.
                # Saturates at 10 scans → quality = 1.0.
                # Single-scan features (likely noise) get quality ≈ 0.1.
                num_scans = feat.get('num_peaks', 1)
                quality   = round(min(1.0, num_scans / 10.0), 4)

                row = [
                    i + 1,
                    round(feat['mz'], 6),
                    round(feat['rt'], 2),
                    round(feat['rt_start'], 2),
                    round(feat['rt_end'], 2),
                    round(feat['intensity'], 2),
                    0,        # charge: unassigned (simple grouping)
                    quality,
                    ms2_str
                ]
                writer.writerow(row)

        else:
            # ── FeatureFinderMetabo path ──────────────────────────────
            for i, feature in enumerate(feature_map):
                ms2_data = feature_ms2.get(i, [])
                ms2_str  = json.dumps(ms2_data) if ms2_data else "[]"

                # RT range from convex hull
                hulls    = feature.getConvexHulls()
                rt_start = feature.getRT()
                rt_end   = feature.getRT()
                if len(hulls) > 0:
                    points = hulls[0].getHullPoints()
                    if len(points) > 0:
                        rts      = [p[0] for p in points]
                        rt_start = min(rts)
                        rt_end   = max(rts)

                row = [
                    i + 1,
                    round(feature.getMZ(), 6),
                    round(feature.getRT(), 2),
                    round(rt_start, 2),
                    round(rt_end, 2),
                    round(feature.getIntensity(), 2),
                    feature.getCharge(),              # 0 = unassigned by FFM
                    round(feature.getOverallQuality(), 4),  # isotope-fit score
                    ms2_str
                ]
                writer.writerow(row)

    print(f"Results saved to {output_path}")


def process_mzml(input_path: str, 
                 output_path: str,
                 mz_tolerance_ppm: float = 10.0,
                 rt_tolerance: float = 30.0,
                 intensity_threshold: float = 1000.0,
                 use_simple: bool = False):
    """
    Main processing function.
    
    Args:
        input_path: Path to input mzML file
        output_path: Path to output CSV file
        mz_tolerance_ppm: m/z tolerance for MS2 matching (ppm)
        rt_tolerance: RT tolerance for MS2 matching (seconds)
        intensity_threshold: Minimum intensity threshold
        use_simple: Force use of simple peak picking
    """
    print(f"Processing: {input_path}")
    
    # Load data
    exp = load_mzml(input_path)
    print(f"Loaded {exp.size()} spectra")
    
    # Count MS levels
    ms1_count = sum(1 for s in exp if s.getMSLevel() == 1)
    ms2_count = sum(1 for s in exp if s.getMSLevel() == 2)
    print(f"MS1 spectra: {ms1_count}, MS2 spectra: {ms2_count}")
    
    # Peak picking (centroiding if needed)
    exp_picked = pick_peaks_centroid(exp)
    
    # Extract MS2 spectra
    ms2_list = extract_ms2_spectra(exp_picked)
    print(f"Extracted {len(ms2_list)} MS2 spectra")
    
    # Detect features
    simple_features = None
    feature_map = None
    
    if use_simple:
        simple_features = simple_peak_picking(exp_picked, intensity_threshold, mz_tolerance_ppm)
    else:
        try:
            feature_map = detect_features(exp_picked)
            if feature_map.size() == 0:
                print("No features detected with FeatureFinderMetabo, trying simple approach...")
                simple_features = simple_peak_picking(exp_picked, intensity_threshold, mz_tolerance_ppm)
        except Exception as e:
            print(f"FeatureFinderMetabo failed: {e}")
            print("Falling back to simple peak picking...")
            simple_features = simple_peak_picking(exp_picked, intensity_threshold, mz_tolerance_ppm)
    
    # Match MS2 to features
    if simple_features:
        # Create a temporary structure for matching
        feature_ms2 = {}
        for i, feat in enumerate(simple_features):
            matched_ms2 = []
            for ms2 in ms2_list:
                prec_mz = ms2['precursor_mz']
                ms2_rt = ms2['rt']
                
                ppm_diff = abs(feat['mz'] - prec_mz) / feat['mz'] * 1e6
                rt_diff = abs(feat['rt'] - ms2_rt)
                
                if ppm_diff <= mz_tolerance_ppm and rt_diff <= rt_tolerance:
                    matched_ms2.extend(ms2['peaks'])
            
            if matched_ms2:
                unique_peaks = list(set(tuple(p) for p in matched_ms2))
                unique_peaks.sort(key=lambda x: x[0])
                matched_ms2 = [list(p) for p in unique_peaks]
            
            feature_ms2[i] = matched_ms2
    else:
        feature_ms2 = match_ms2_to_features(feature_map, ms2_list, 
                                            mz_tolerance_ppm, rt_tolerance)
    
    # Count features with MS2
    ms2_matched = sum(1 for v in feature_ms2.values() if v)
    total_features = len(simple_features) if simple_features else feature_map.size()
    print(f"Features with MS2 data: {ms2_matched}/{total_features}")
    
    # Export to CSV
    features_to_csv(feature_map, feature_ms2, output_path, simple_features)
    
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Metabolomics peak picking from mzML files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python peak_picking.py input.mzML output.csv
  python peak_picking.py input.mzML output.csv --mz-tolerance 15 --rt-tolerance 60
  python peak_picking.py input.mzML output.csv --simple
        """
    )
    
    parser.add_argument('input', help='Input mzML file path')
    parser.add_argument('output', help='Output CSV file path')
    parser.add_argument('--mz-tolerance', type=float, default=10.0,
                        help='m/z tolerance in ppm for MS2 matching (default: 10)')
    parser.add_argument('--rt-tolerance', type=float, default=30.0,
                        help='RT tolerance in seconds for MS2 matching (default: 30)')
    parser.add_argument('--intensity-threshold', type=float, default=1000.0,
                        help='Minimum intensity threshold (default: 1000)')
    parser.add_argument('--simple', action='store_true',
                        help='Use simple peak picking instead of FeatureFinderMetabo')
    
    args = parser.parse_args()
    
    # Validate input file
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        return 1
    
    # Process
    try:
        process_mzml(
            args.input,
            args.output,
            mz_tolerance_ppm=args.mz_tolerance,
            rt_tolerance=args.rt_tolerance,
            intensity_threshold=args.intensity_threshold,
            use_simple=args.simple
        )
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())
