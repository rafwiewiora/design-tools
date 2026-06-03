#!/usr/bin/env python
"""
Generate medicinal chemistry insights summary from the MMP-ADME database.

Analyzes transforms across all ADME endpoints to extract actionable medchem rules:
- Multi-objective optimization (transforms improving multiple properties)
- Common SAR rules validated by data
- Risk transformations (worsen ADME profiles)
- Endpoint-specific optimization guides
- Conflicting effects (improve one, worsen another)
"""

import os
import re
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).parent.parent
MMP_DIR = PROJECT_DIR / "data" / "mmp_databases"
ANALYSIS_DIR = PROJECT_DIR / "analysis"
REPORTS_DIR = PROJECT_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Minimum number of pairs for a transform to be considered
MIN_PAIRS = 3

# Endpoint definitions with directionality
# "good_direction": the sign of mean_delta that indicates improvement
ENDPOINTS = {
    'cyp3a4_binary': {
        'label': 'CYP3A4 Inhibition (binary)',
        'short': 'CYP3A4 bin',
        'good_direction': 'negative',  # negative delta = less inhibition = good
        'good_label': 'reduced CYP3A4 inhibition',
        'bad_label': 'increased CYP3A4 inhibition',
        'unit': 'binary (0/1)',
    },
    'cyp3a4_pic50': {
        'label': 'CYP3A4 Inhibition (pIC50)',
        'short': 'CYP3A4 pIC50',
        'good_direction': 'negative',  # negative delta = reduced inhibition potency = good
        'good_label': 'reduced CYP3A4 inhibition potency',
        'bad_label': 'increased CYP3A4 inhibition potency',
        'unit': 'pIC50',
    },
    'microsomal_clint': {
        'label': 'Microsomal Clearance (CLint)',
        'short': 'HLM CLint',
        'good_direction': 'negative',  # negative delta = lower clearance = better stability
        'good_label': 'improved microsomal stability',
        'bad_label': 'reduced microsomal stability',
        'unit': 'log CLint',
    },
    'microsomal_t12': {
        'label': 'Microsomal Half-life (t1/2)',
        'short': 'HLM t1/2',
        'good_direction': 'positive',  # positive delta = longer half-life = better
        'good_label': 'increased microsomal half-life',
        'bad_label': 'decreased microsomal half-life',
        'unit': 't1/2',
    },
    'hepatocyte_clint': {
        'label': 'Hepatocyte Clearance (CLint)',
        'short': 'Hep CLint',
        'good_direction': 'negative',  # negative delta = lower clearance = better stability
        'good_label': 'improved hepatocyte stability',
        'bad_label': 'reduced hepatocyte stability',
        'unit': 'log CLint',
    },
    'microsomal_human_binary': {
        'label': 'HLM Stability (binary)',
        'short': 'HLM bin',
        'good_direction': 'negative',  # negative = less metabolized = more stable = good
        'good_label': 'improved HLM stability',
        'bad_label': 'reduced HLM stability',
        'unit': 'binary (0/1)',
    },
    'cyp1a2_binary': {
        'label': 'CYP1A2 Inhibition (binary)',
        'short': 'CYP1A2 bin',
        'good_direction': 'negative',
        'good_label': 'reduced CYP1A2 inhibition',
        'bad_label': 'increased CYP1A2 inhibition',
        'unit': 'binary (0/1)',
    },
    'cyp2c9_binary': {
        'label': 'CYP2C9 Inhibition (binary)',
        'short': 'CYP2C9 bin',
        'good_direction': 'negative',
        'good_label': 'reduced CYP2C9 inhibition',
        'bad_label': 'increased CYP2C9 inhibition',
        'unit': 'binary (0/1)',
    },
    'cyp2c9_pic50': {
        'label': 'CYP2C9 Inhibition (pIC50)',
        'short': 'CYP2C9 pIC50',
        'good_direction': 'negative',
        'good_label': 'reduced CYP2C9 inhibition potency',
        'bad_label': 'increased CYP2C9 inhibition potency',
        'unit': 'pIC50',
    },
    'cyp2c19_binary': {
        'label': 'CYP2C19 Inhibition (binary)',
        'short': 'CYP2C19 bin',
        'good_direction': 'negative',
        'good_label': 'reduced CYP2C19 inhibition',
        'bad_label': 'increased CYP2C19 inhibition',
        'unit': 'binary (0/1)',
    },
    'cyp2d6_binary': {
        'label': 'CYP2D6 Inhibition (binary)',
        'short': 'CYP2D6 bin',
        'good_direction': 'negative',
        'good_label': 'reduced CYP2D6 inhibition',
        'bad_label': 'increased CYP2D6 inhibition',
        'unit': 'binary (0/1)',
    },
}

# ============================================================================
# Medchem category classification
# ============================================================================

# Pattern-based classification of SMILES transforms into medchem categories.
# Each entry is (pattern_lhs, pattern_rhs, category_name, human_readable_description).
# We try matching both directions of a transform.

KNOWN_MEDCHEM_RULES = [
    # Halogen swaps
    (r'^Cl\[\*:1\]$', r'^F\[\*:1\]$', 'Halogen swap', 'Cl -> F swap'),
    (r'^F\[\*:1\]$', r'^Cl\[\*:1\]$', 'Halogen swap', 'F -> Cl swap'),
    (r'^Br\[\*:1\]$', r'^Cl\[\*:1\]$', 'Halogen swap', 'Br -> Cl swap'),
    (r'^Cl\[\*:1\]$', r'^Br\[\*:1\]$', 'Halogen swap', 'Cl -> Br swap'),
    (r'^F\[\*:1\]$', r'^Br\[\*:1\]$', 'Halogen swap', 'F -> Br swap'),
    (r'^Br\[\*:1\]$', r'^F\[\*:1\]$', 'Halogen swap', 'Br -> F swap'),
    # Halogen to H (removal)
    (r'^Cl\[\*:1\]$', r'^\[\*:1\]', 'Halogen removal', 'Cl removal'),
    (r'^F\[\*:1\]$', r'^\[\*:1\]', 'Halogen removal', 'F removal'),
    # Halogen on ring
    (r'Clc1ccc\(\[\*:1\]\)cc1', r'c1ccc\(\[\*:1\]\)cc1', 'Halogen swap (ring)', 'p-Cl-phenyl -> phenyl'),
    (r'Fc1ccc\(\[\*:1\]\)cc1', r'c1ccc\(\[\*:1\]\)cc1', 'Halogen swap (ring)', 'p-F-phenyl -> phenyl'),
    (r'Clc1ccc\(\[\*:1\]\)cc1', r'Fc1ccc\(\[\*:1\]\)cc1', 'Halogen swap (ring)', 'p-Cl-phenyl -> p-F-phenyl'),
    (r'Fc1ccc\(\[\*:1\]\)cc1', r'Clc1ccc\(\[\*:1\]\)cc1', 'Halogen swap (ring)', 'p-F-phenyl -> p-Cl-phenyl'),
]


def classify_transform(smirks):
    """Classify a SMIRKS transform into a medicinal chemistry category."""
    if '>>' not in smirks:
        return 'Uncategorized', smirks

    lhs, rhs = smirks.split('>>')

    # Try known rules first
    for pat_l, pat_r, cat, desc in KNOWN_MEDCHEM_RULES:
        if re.match(pat_l, lhs) and re.match(pat_r, rhs):
            return cat, desc

    # Heuristic pattern matching
    # --- Halogen patterns ---
    halogen_pat = re.compile(r'(F|Cl|Br|I)')
    lhs_halogens = set(halogen_pat.findall(lhs))
    rhs_halogens = set(halogen_pat.findall(rhs))
    if lhs_halogens != rhs_halogens and (lhs_halogens or rhs_halogens):
        if not lhs_halogens or not rhs_halogens:
            # One side has halogens, the other doesn't (or different)
            pass  # fall through to more specific checks below
        else:
            return 'Halogen swap', smirks

    # --- Fluorination / CF3 ---
    if 'FC(F)(F)' in lhs or 'FC(F)(F)' in rhs:
        return 'Fluorination / CF3', smirks
    if ('F[' in lhs or 'F[' in rhs) and lhs_halogens != rhs_halogens:
        return 'Fluorination', smirks

    # --- Methyl / ethyl / chain modifications ---
    chain_patterns = [
        (r'^C\[\*:1\]$', r'^CC\[\*:1\]$', 'Chain extension', 'methyl -> ethyl'),
        (r'^CC\[\*:1\]$', r'^C\[\*:1\]$', 'Chain truncation', 'ethyl -> methyl'),
        (r'^CC\[\*:1\]$', r'^CCC\[\*:1\]$', 'Chain extension', 'ethyl -> propyl'),
        (r'^CCC\[\*:1\]$', r'^CC\[\*:1\]$', 'Chain truncation', 'propyl -> ethyl'),
        (r'^CCC\[\*:1\]$', r'^C\[\*:1\]$', 'Chain truncation', 'propyl -> methyl'),
        (r'^CCCC\[\*:1\]$', r'^CC\[\*:1\]$', 'Chain truncation', 'butyl -> ethyl'),
        (r'^CCCC\[\*:1\]$', r'^CCC\[\*:1\]$', 'Chain truncation', 'butyl -> propyl'),
        (r'^C\[\*:1\]$', r'^CCC\[\*:1\]$', 'Chain extension', 'methyl -> propyl'),
    ]
    for pat_l, pat_r, cat, desc in chain_patterns:
        if re.match(pat_l, lhs) and re.match(pat_r, rhs):
            return cat, desc

    # --- Branching ---
    if 'CC(C)' in lhs or 'CC(C)' in rhs:
        if 'CC(C)(C)' in lhs or 'CC(C)(C)' in rhs:
            return 'Branching (tert-butyl)', smirks
        return 'Branching (isopropyl)', smirks

    # --- Cyclopropyl ---
    if 'C1CC1' in lhs or 'C1CC1' in rhs:
        return 'Cyclopropyl modification', smirks

    # --- Ring changes ---
    # Phenyl-containing transforms
    phenyl = r'c1ccc\(\[\*:1\]\)cc1'
    if re.search(phenyl, lhs) or re.search(phenyl, rhs):
        # Check for heteroaromatic swaps
        if 'c1cnc' in lhs or 'c1cnc' in rhs or 'c1ccn' in lhs or 'c1ccn' in rhs:
            return 'Ring: phenyl <-> pyridine/pyrimidine', smirks
        if 'c1csc' in lhs or 'c1csc' in rhs:
            return 'Ring: phenyl <-> thiophene', smirks
        if 'c1coc' in lhs or 'c1coc' in rhs or 'c1cc.*co1' in lhs:
            return 'Ring: phenyl <-> furan', smirks
        if 'c1c.*co1' in lhs or 'c1c.*co1' in rhs:
            return 'Ring: phenyl <-> oxazole/isoxazole', smirks
        if 'COc1ccc' in lhs or 'COc1ccc' in rhs:
            return 'Ring substitution (methoxy-phenyl)', smirks
        # Generic phenyl modification
        if re.search(phenyl, lhs) and not re.search(phenyl, rhs):
            return 'Ring change (phenyl removal)', smirks
        if not re.search(phenyl, lhs) and re.search(phenyl, rhs):
            return 'Ring change (phenyl addition)', smirks
        return 'Ring modification', smirks

    # Generic aromatic ring changes
    if ('c1' in lhs or 'c1' in rhs) and ('n' in lhs or 'n' in rhs):
        return 'Heteroaromatic modification', smirks
    if 'c1' in lhs or 'c1' in rhs:
        return 'Aromatic ring modification', smirks

    # Saturated ring changes
    if ('C1CC' in lhs or 'C1CC' in rhs) and ('O' in lhs or 'O' in rhs or 'N' in lhs or 'N' in rhs):
        return 'Saturated heterocycle modification', smirks
    if 'C1CC' in lhs or 'C1CC' in rhs:
        return 'Saturated ring modification', smirks

    # --- Heteroatom modifications ---
    if 'CO[' in lhs or 'CO[' in rhs or 'OC[' in lhs or 'OC[' in rhs:
        return 'O-methylation / demethylation', smirks
    if 'N#C' in lhs or 'N#C' in rhs:
        return 'Nitrile modification', smirks
    if 'CN(' in lhs or 'CN(' in rhs or 'N(C)' in lhs or 'N(C)' in rhs:
        return 'N-alkylation', smirks
    if ('N' in lhs or 'N' in rhs) and ('O' in lhs or 'O' in rhs):
        return 'N/O heteroatom swap', smirks
    if 'S(=O)(=O)' in lhs or 'S(=O)(=O)' in rhs:
        return 'Sulfonyl modification', smirks
    if 'S(=O)' in lhs or 'S(=O)' in rhs:
        return 'Sulfoxide modification', smirks
    if 'S' in lhs or 'S' in rhs:
        return 'Sulfur modification', smirks
    if 'O' in lhs or 'O' in rhs:
        return 'Oxygen modification', smirks
    if 'N' in lhs or 'N' in rhs:
        return 'Nitrogen modification', smirks

    # --- Catch-all ---
    if 'C' in lhs and 'C' in rhs:
        return 'Carbon skeleton modification', smirks

    return 'Uncategorized', smirks


def is_beneficial(mean_delta, endpoint_key):
    """Check if a transform mean_delta is beneficial for the given endpoint."""
    info = ENDPOINTS[endpoint_key]
    if info['good_direction'] == 'negative':
        return mean_delta < 0
    else:
        return mean_delta > 0


def is_detrimental(mean_delta, endpoint_key):
    """Check if a transform mean_delta is detrimental for the given endpoint."""
    return not is_beneficial(mean_delta, endpoint_key) and mean_delta != 0


def effect_magnitude(mean_delta, endpoint_key):
    """Return a qualitative magnitude string."""
    info = ENDPOINTS[endpoint_key]
    val = abs(mean_delta)
    # For binary endpoints, different thresholds
    if 'binary' in endpoint_key:
        if val >= 0.2:
            return 'strong'
        elif val >= 0.1:
            return 'moderate'
        elif val >= 0.05:
            return 'weak'
        else:
            return 'negligible'
    else:
        # Continuous endpoints (pIC50, log CLint, t1/2)
        if val >= 0.3:
            return 'strong'
        elif val >= 0.15:
            return 'moderate'
        elif val >= 0.05:
            return 'weak'
        else:
            return 'negligible'


def load_all_transforms():
    """Load all transform CSVs and return a dict of DataFrames."""
    transforms = {}
    for endpoint_key in ENDPOINTS:
        filepath = MMP_DIR / f"{endpoint_key}_transforms.csv"
        if filepath.exists():
            df = pd.read_csv(filepath)
            df = df[df['num_pairs'] >= MIN_PAIRS].copy()
            df['category'], df['description'] = zip(
                *df['transform'].apply(classify_transform)
            )
            transforms[endpoint_key] = df
            logger.info(f"Loaded {endpoint_key}: {len(df)} transforms (>= {MIN_PAIRS} pairs)")
        else:
            logger.warning(f"Transform file not found: {filepath}")
    return transforms


def load_cross_endpoint():
    """Load cross-endpoint transforms."""
    filepath = ANALYSIS_DIR / "cross_endpoint_transforms.csv"
    if filepath.exists():
        df = pd.read_csv(filepath)
        logger.info(f"Loaded cross-endpoint data: {len(df)} transforms")
        return df
    logger.warning(f"Cross-endpoint file not found: {filepath}")
    return None


# ============================================================================
# Analysis functions
# ============================================================================

def find_multi_objective_wins(transforms):
    """Find transforms that improve multiple ADME properties simultaneously."""
    # Build a map: transform -> {endpoint: mean_delta, pairs}
    transform_effects = defaultdict(dict)

    for endpoint_key, df in transforms.items():
        for _, row in df.iterrows():
            t = row['transform']
            transform_effects[t][endpoint_key] = {
                'mean_delta': row['mean_delta'],
                'num_pairs': row['num_pairs'],
                'median_delta': row['median_delta'],
            }

    # Find transforms that are beneficial in 2+ endpoints
    multi_wins = []
    for t, effects in transform_effects.items():
        beneficial_endpoints = []
        detrimental_endpoints = []
        for ep, data in effects.items():
            if is_beneficial(data['mean_delta'], ep) and effect_magnitude(data['mean_delta'], ep) != 'negligible':
                beneficial_endpoints.append((ep, data))
            elif is_detrimental(data['mean_delta'], ep) and effect_magnitude(data['mean_delta'], ep) != 'negligible':
                detrimental_endpoints.append((ep, data))

        if len(beneficial_endpoints) >= 2:
            cat, desc = classify_transform(t)
            multi_wins.append({
                'transform': t,
                'category': cat,
                'num_beneficial': len(beneficial_endpoints),
                'num_detrimental': len(detrimental_endpoints),
                'beneficial_endpoints': beneficial_endpoints,
                'detrimental_endpoints': detrimental_endpoints,
                'total_pairs': sum(d['num_pairs'] for d in effects.values()),
            })

    # Sort by number of beneficial endpoints (desc), then total pairs (desc)
    multi_wins.sort(key=lambda x: (-x['num_beneficial'], -x['total_pairs']))
    return multi_wins


def find_conflicting_transforms(transforms):
    """Find transforms that improve one property but worsen another."""
    transform_effects = defaultdict(dict)

    for endpoint_key, df in transforms.items():
        for _, row in df.iterrows():
            t = row['transform']
            transform_effects[t][endpoint_key] = {
                'mean_delta': row['mean_delta'],
                'num_pairs': row['num_pairs'],
            }

    conflicts = []
    for t, effects in transform_effects.items():
        beneficial = []
        detrimental = []
        for ep, data in effects.items():
            mag = effect_magnitude(data['mean_delta'], ep)
            if mag == 'negligible':
                continue
            if is_beneficial(data['mean_delta'], ep):
                beneficial.append((ep, data, mag))
            elif is_detrimental(data['mean_delta'], ep):
                detrimental.append((ep, data, mag))

        if len(beneficial) >= 1 and len(detrimental) >= 1:
            cat, desc = classify_transform(t)
            conflicts.append({
                'transform': t,
                'category': cat,
                'beneficial': beneficial,
                'detrimental': detrimental,
                'total_pairs': sum(d['num_pairs'] for d in effects.values()),
            })

    conflicts.sort(key=lambda x: (-len(x['beneficial']) - len(x['detrimental']), -x['total_pairs']))
    return conflicts


def find_risk_transforms(transforms):
    """Find transforms that commonly worsen ADME profiles across endpoints."""
    transform_effects = defaultdict(dict)

    for endpoint_key, df in transforms.items():
        for _, row in df.iterrows():
            t = row['transform']
            transform_effects[t][endpoint_key] = {
                'mean_delta': row['mean_delta'],
                'num_pairs': row['num_pairs'],
            }

    risks = []
    for t, effects in transform_effects.items():
        detrimental_eps = []
        for ep, data in effects.items():
            mag = effect_magnitude(data['mean_delta'], ep)
            if is_detrimental(data['mean_delta'], ep) and mag != 'negligible':
                detrimental_eps.append((ep, data, mag))

        if len(detrimental_eps) >= 1:
            cat, desc = classify_transform(t)
            total_pairs = sum(d['num_pairs'] for d in effects.values())
            # Prioritize transforms detrimental in many endpoints and with strong effects
            risks.append({
                'transform': t,
                'category': cat,
                'detrimental': detrimental_eps,
                'num_detrimental': len(detrimental_eps),
                'total_pairs': total_pairs,
            })

    risks.sort(key=lambda x: (-x['num_detrimental'], -x['total_pairs']))
    return risks


def get_endpoint_top_transforms(df, endpoint_key, n=15):
    """Get top beneficial and detrimental transforms for an endpoint."""
    info = ENDPOINTS[endpoint_key]

    if info['good_direction'] == 'negative':
        beneficial = df.nsmallest(n, 'mean_delta')
        detrimental = df.nlargest(n, 'mean_delta')
    else:
        beneficial = df.nlargest(n, 'mean_delta')
        detrimental = df.nsmallest(n, 'mean_delta')

    # Filter out negligible effects
    beneficial = beneficial[beneficial['mean_delta'].apply(
        lambda x: effect_magnitude(x, endpoint_key) != 'negligible'
    )]
    detrimental = detrimental[detrimental['mean_delta'].apply(
        lambda x: effect_magnitude(x, endpoint_key) != 'negligible'
    )]

    return beneficial, detrimental


def find_common_sar_rules(transforms):
    """Identify well-known medchem SAR rules and check if data validates them."""
    # Define known SAR rules with expected effects
    known_rules = [
        {
            'name': 'Cl -> F swap (halogen exchange)',
            'pattern': 'Cl[*:1]>>F[*:1]',
            'expected': 'Often improves metabolic stability and reduces lipophilicity',
        },
        {
            'name': 'F -> Cl swap (halogen exchange)',
            'pattern': 'F[*:1]>>Cl[*:1]',
            'expected': 'May increase metabolic liability but improve potency',
        },
        {
            'name': 'Methoxy -> H (demethylation)',
            'pattern': 'CO[*:1]>>',
            'search_fragments': ['CO[*:1]>>[*:1]', 'CO[*:1]>>C[*:1]', 'CO[*:1]>>F[*:1]'],
            'expected': 'Removal of metabolically labile methoxy group, may improve stability',
        },
        {
            'name': 'CF3 -> Cl swap',
            'pattern': 'FC(F)(F)[*:1]>>Cl[*:1]',
            'expected': 'Reduces molecular weight and lipophilicity',
        },
        {
            'name': 'Ethyl -> Methyl (chain truncation)',
            'pattern': 'CC[*:1]>>C[*:1]',
            'expected': 'Reduces lipophilicity, may improve metabolic stability',
        },
        {
            'name': 'iPr -> Methyl (reduce branching)',
            'pattern': 'CC(C)[*:1]>>C[*:1]',
            'expected': 'Reduces lipophilicity and metabolic soft spots',
        },
        {
            'name': 'Phenyl -> Pyridine (aza-substitution)',
            'pattern_contains': ['c1ccc([*:1])cc1>>c1cnc', 'c1ccc([*:1])cc1>>c1ccn'],
            'expected': 'Reduces lipophilicity, may improve solubility and metabolic stability',
        },
        {
            'name': 'Phenyl -> Thiophene swap',
            'pattern': 'c1ccc([*:1])cc1>>c1csc([*:1])c1',
            'expected': 'Classical bioisostere; may affect metabolic profile',
        },
        {
            'name': 'p-Cl phenyl -> phenyl (Cl removal from ring)',
            'pattern': 'Clc1ccc([*:1])cc1>>c1ccc([*:1])cc1',
            'expected': 'Reduces lipophilicity, may reduce CYP inhibition risk',
        },
        {
            'name': 'p-F phenyl -> phenyl (F removal from ring)',
            'pattern': 'Fc1ccc([*:1])cc1>>c1ccc([*:1])cc1',
            'expected': 'Removal of metabolic blocking fluorine',
        },
        {
            'name': 'Methyl -> Cyclopropyl',
            'pattern': 'C[*:1]>>C1CC1[*:1]',
            'expected': 'Metabolic stabilization strategy; cyclopropyl resists oxidation',
        },
        {
            'name': 'tBu -> iPr (reduce bulk)',
            'pattern': 'CC(C)(C)[*:1]>>CC(C)[*:1]',
            'expected': 'Reduces lipophilicity and steric bulk',
        },
        {
            'name': 'N-demethylation',
            'pattern_contains': ['CN(C)[*:1]>>CN[*:1]', 'CN(C)[*:1]>>NH[*:1]'],
            'expected': 'Removes metabolic soft spot; may improve CYP profile',
        },
        {
            'name': 'Methyl -> Chloro',
            'pattern': 'C[*:1]>>Cl[*:1]',
            'expected': 'Classical bioisostere; similar van der Waals radius',
        },
        {
            'name': 'Methyl -> Fluoro',
            'pattern': 'C[*:1]>>F[*:1]',
            'expected': 'Metabolic blocker strategy; blocks oxidative metabolism',
        },
    ]

    results = []
    for rule in known_rules:
        observed = {}
        for endpoint_key, df in transforms.items():
            # Try exact match first
            if 'pattern' in rule:
                match = df[df['transform'] == rule['pattern']]
                if len(match) > 0:
                    row = match.iloc[0]
                    observed[endpoint_key] = {
                        'mean_delta': row['mean_delta'],
                        'num_pairs': row['num_pairs'],
                        'median_delta': row['median_delta'],
                    }
            # Try contains-based search
            if 'pattern_contains' in rule:
                for pat in rule['pattern_contains']:
                    match = df[df['transform'].str.contains(pat, regex=False)]
                    if len(match) > 0:
                        row = match.iloc[0]
                        observed[endpoint_key] = {
                            'mean_delta': row['mean_delta'],
                            'num_pairs': row['num_pairs'],
                            'median_delta': row['median_delta'],
                            'actual_transform': row['transform'],
                        }
                        break
            # Also try search fragments
            if 'search_fragments' in rule:
                for frag in rule['search_fragments']:
                    match = df[df['transform'] == frag]
                    if len(match) > 0:
                        row = match.iloc[0]
                        if endpoint_key not in observed:
                            observed[endpoint_key] = {
                                'mean_delta': row['mean_delta'],
                                'num_pairs': row['num_pairs'],
                                'median_delta': row['median_delta'],
                                'actual_transform': row['transform'],
                            }

        results.append({
            'rule': rule,
            'observed': observed,
        })

    return results


# ============================================================================
# Report generation
# ============================================================================

def generate_report(transforms, cross_df):
    """Generate the comprehensive medicinal chemistry insights report."""
    lines = []

    def add(text=''):
        lines.append(text)

    def add_section(num, title):
        add()
        add('=' * 80)
        add(f'{num}. {title}')
        add('=' * 80)
        add()

    def add_subsection(title):
        add()
        add(f'  {title}')
        add(f'  {"-" * len(title)}')
        add()

    # Header
    add('=' * 80)
    add('MEDICINAL CHEMISTRY INSIGHTS FROM MMP-ADME DATABASE')
    add(f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}')
    add('=' * 80)
    add()
    add('This report provides actionable medicinal chemistry insights derived from')
    add('matched molecular pair (MMP) analysis across multiple ADME endpoints.')
    add(f'Minimum statistical support: {MIN_PAIRS} pairs per transform.')
    add()
    add('Endpoints analyzed:')
    for key, info in ENDPOINTS.items():
        if key in transforms:
            n = len(transforms[key])
            add(f'  - {info["label"]}: {n} transforms')
    add()
    add('Directionality conventions:')
    for key, info in ENDPOINTS.items():
        if key in transforms:
            add(f'  - {info["short"]}: {info["good_direction"]} delta = {info["good_label"]}')

    # ========================================================================
    # Section 1: Common SAR Rules
    # ========================================================================
    add_section(1, 'COMMON SAR RULES VALIDATED BY DATA')
    add('Well-known medicinal chemistry rules evaluated against the MMP database.')
    add('Each rule is assessed for support across all available endpoints.')

    sar_results = find_common_sar_rules(transforms)

    for i, result in enumerate(sar_results, 1):
        rule = result['rule']
        observed = result['observed']

        add()
        add(f'  Rule {i}: {rule["name"]}')
        add(f'  Expected: {rule["expected"]}')

        if not observed:
            add(f'  Status: NOT OBSERVED in data (insufficient pairs or not present)')
        else:
            # Assess validation
            beneficial_count = 0
            detrimental_count = 0
            for ep, data in observed.items():
                if is_beneficial(data['mean_delta'], ep):
                    beneficial_count += 1
                elif is_detrimental(data['mean_delta'], ep):
                    detrimental_count += 1

            if beneficial_count > 0 and detrimental_count == 0:
                status = 'VALIDATED'
            elif beneficial_count > detrimental_count:
                status = 'PARTIALLY VALIDATED (some endpoints show adverse effects)'
            elif detrimental_count > beneficial_count:
                status = 'CONTRADICTED by data'
            elif beneficial_count == 0 and detrimental_count == 0:
                status = 'NEUTRAL (negligible effects observed)'
            else:
                status = 'MIXED (conflicting endpoint effects)'

            add(f'  Status: {status}')
            add(f'  Observed effects:')
            for ep, data in observed.items():
                info = ENDPOINTS[ep]
                mag = effect_magnitude(data['mean_delta'], ep)
                direction = 'beneficial' if is_beneficial(data['mean_delta'], ep) else (
                    'detrimental' if is_detrimental(data['mean_delta'], ep) else 'neutral'
                )
                actual = data.get('actual_transform', '')
                suffix = f'  [{actual}]' if actual else ''
                add(f'    {info["short"]:>15s}: delta = {data["mean_delta"]:+.4f}  '
                    f'(n={data["num_pairs"]:>4d}, {mag:>8s}, {direction}){suffix}')

    # ========================================================================
    # Section 2: Multi-objective Optimization Rules
    # ========================================================================
    add_section(2, 'MULTI-OBJECTIVE OPTIMIZATION RULES')
    add('Transforms that improve multiple ADME properties simultaneously.')
    add('These are high-value transformations for lead optimization.')

    multi_wins = find_multi_objective_wins(transforms)

    if not multi_wins:
        add()
        add('  No multi-objective wins found (insufficient cross-endpoint data).')
    else:
        # Group by number of beneficial endpoints
        by_count = defaultdict(list)
        for mw in multi_wins:
            by_count[mw['num_beneficial']].append(mw)

        for count in sorted(by_count.keys(), reverse=True):
            items = by_count[count]
            add_subsection(f'Transforms improving {count} endpoints ({len(items)} found)')

            for item in items[:20]:  # limit output
                add(f'  Transform: {item["transform"]}')
                add(f'  Category:  {item["category"]}')
                add(f'  Total pairs across endpoints: {item["total_pairs"]}')

                add(f'  Beneficial effects:')
                for ep, data in item['beneficial_endpoints']:
                    info = ENDPOINTS[ep]
                    mag = effect_magnitude(data['mean_delta'], ep)
                    add(f'    + {info["short"]:>15s}: delta = {data["mean_delta"]:+.4f}  '
                        f'(n={data["num_pairs"]:>4d}, {mag}) -> {info["good_label"]}')

                if item['detrimental_endpoints']:
                    add(f'  Trade-offs:')
                    for ep, data in item['detrimental_endpoints']:
                        info = ENDPOINTS[ep]
                        mag = effect_magnitude(data['mean_delta'], ep)
                        add(f'    - {info["short"]:>15s}: delta = {data["mean_delta"]:+.4f}  '
                            f'(n={data["num_pairs"]:>4d}, {mag}) -> {info["bad_label"]}')
                else:
                    add(f'  Trade-offs: NONE (clean multi-objective win)')

                add()

    # ========================================================================
    # Section 3: Risk Transformations
    # ========================================================================
    add_section(3, 'RISK TRANSFORMATIONS')
    add('Transforms that commonly worsen ADME profiles. These should be approached')
    add('with caution during lead optimization.')

    risks = find_risk_transforms(transforms)

    # Focus on transforms detrimental in 2+ endpoints, or strongly detrimental in 1
    high_risks = [r for r in risks if r['num_detrimental'] >= 2]
    single_strong_risks = [
        r for r in risks
        if r['num_detrimental'] == 1
        and any(mag == 'strong' for _, _, mag in r['detrimental'])
        and r['total_pairs'] >= 5
    ]

    add_subsection(f'Multi-endpoint risk transforms ({len(high_risks)} found)')
    add('  These transforms worsen 2 or more ADME properties.')
    add()

    for item in high_risks[:25]:
        add(f'  RISK: {item["transform"]}')
        add(f'  Category: {item["category"]}')
        for ep, data, mag in item['detrimental']:
            info = ENDPOINTS[ep]
            add(f'    ! {info["short"]:>15s}: delta = {data["mean_delta"]:+.4f}  '
                f'(n={data["num_pairs"]:>4d}, {mag}) -> {info["bad_label"]}')
        add()

    add_subsection(f'Strong single-endpoint risks ({len(single_strong_risks)} found, top 20)')
    add('  These transforms strongly worsen a single ADME property.')
    add()

    for item in single_strong_risks[:20]:
        ep, data, mag = item['detrimental'][0]
        info = ENDPOINTS[ep]
        add(f'  RISK: {item["transform"]}')
        add(f'  Category: {item["category"]}')
        add(f'    ! {info["short"]:>15s}: delta = {data["mean_delta"]:+.4f}  '
            f'(n={data["num_pairs"]:>4d}, {mag}) -> {info["bad_label"]}')
        add()

    # ========================================================================
    # Section 4: Endpoint-specific Optimization Guides
    # ========================================================================
    add_section(4, 'ENDPOINT-SPECIFIC OPTIMIZATION GUIDES')
    add('Best and worst transforms for each ADME endpoint.')

    for endpoint_key, df in transforms.items():
        info = ENDPOINTS[endpoint_key]
        add_subsection(f'{info["label"]}')
        add(f'  Goal: {info["good_label"]} ({info["good_direction"]} delta)')
        add(f'  Total transforms analyzed: {len(df)}')
        add()

        beneficial, detrimental = get_endpoint_top_transforms(df, endpoint_key, n=15)

        # Beneficial transforms
        add(f'  TOP BENEFICIAL TRANSFORMS (improve {info["short"]}):')
        add(f'  {"Transform":<60s} {"Delta":>8s} {"Median":>8s} {"Pairs":>6s} {"Mag":>10s} {"Category"}')
        add(f'  {"-"*60} {"-"*8} {"-"*8} {"-"*6} {"-"*10} {"-"*30}')

        for _, row in beneficial.head(15).iterrows():
            mag = effect_magnitude(row['mean_delta'], endpoint_key)
            t_str = row['transform'][:60]
            add(f'  {t_str:<60s} {row["mean_delta"]:>+8.4f} {row["median_delta"]:>+8.4f} '
                f'{row["num_pairs"]:>6d} {mag:>10s} {row["category"]}')
        add()

        # Detrimental transforms
        add(f'  TOP DETRIMENTAL TRANSFORMS (worsen {info["short"]}):')
        add(f'  {"Transform":<60s} {"Delta":>8s} {"Median":>8s} {"Pairs":>6s} {"Mag":>10s} {"Category"}')
        add(f'  {"-"*60} {"-"*8} {"-"*8} {"-"*6} {"-"*10} {"-"*30}')

        for _, row in detrimental.head(15).iterrows():
            mag = effect_magnitude(row['mean_delta'], endpoint_key)
            t_str = row['transform'][:60]
            add(f'  {t_str:<60s} {row["mean_delta"]:>+8.4f} {row["median_delta"]:>+8.4f} '
                f'{row["num_pairs"]:>6d} {mag:>10s} {row["category"]}')
        add()

        # Category summary
        add(f'  CATEGORY SUMMARY (average effect by medchem category):')
        cat_summary = df.groupby('category').agg(
            n_transforms=('transform', 'count'),
            total_pairs=('num_pairs', 'sum'),
            mean_effect=('mean_delta', 'mean'),
            median_effect=('mean_delta', 'median'),
        ).sort_values('mean_effect', ascending=(info['good_direction'] == 'negative'))

        add(f'  {"Category":<45s} {"#Trans":>7s} {"#Pairs":>7s} {"Avg delta":>10s} {"Med delta":>10s} {"Verdict"}')
        add(f'  {"-"*45} {"-"*7} {"-"*7} {"-"*10} {"-"*10} {"-"*20}')

        for cat, crow in cat_summary.iterrows():
            if crow['n_transforms'] < 2:
                continue
            verdict_val = crow['mean_effect']
            if effect_magnitude(verdict_val, endpoint_key) == 'negligible':
                verdict = 'Neutral'
            elif is_beneficial(verdict_val, endpoint_key):
                verdict = 'Beneficial'
            else:
                verdict = 'Detrimental'

            add(f'  {cat:<45s} {crow["n_transforms"]:>7.0f} {crow["total_pairs"]:>7.0f} '
                f'{crow["mean_effect"]:>+10.4f} {crow["median_effect"]:>+10.4f} {verdict}')
        add()

    # ========================================================================
    # Section 5: Conflicting Effects
    # ========================================================================
    add_section(5, 'CONFLICTING EFFECTS')
    add('Transforms that improve one ADME property but worsen another.')
    add('These require careful balancing during optimization.')

    conflicts = find_conflicting_transforms(transforms)

    if not conflicts:
        add()
        add('  No conflicting transforms found.')
    else:
        add()
        add(f'  Total conflicting transforms identified: {len(conflicts)}')
        add()

        for item in conflicts[:30]:
            add(f'  Transform: {item["transform"]}')
            add(f'  Category:  {item["category"]}')
            add(f'  IMPROVES:')
            for ep, data, mag in item['beneficial']:
                info = ENDPOINTS[ep]
                add(f'    + {info["short"]:>15s}: delta = {data["mean_delta"]:+.4f}  '
                    f'(n={data["num_pairs"]:>4d}, {mag}) -> {info["good_label"]}')
            add(f'  WORSENS:')
            for ep, data, mag in item['detrimental']:
                info = ENDPOINTS[ep]
                add(f'    - {info["short"]:>15s}: delta = {data["mean_delta"]:+.4f}  '
                    f'(n={data["num_pairs"]:>4d}, {mag}) -> {info["bad_label"]}')
            add()

    # ========================================================================
    # Section 6: Cross-endpoint Analysis Summary
    # ========================================================================
    add_section(6, 'CROSS-ENDPOINT ANALYSIS')
    add('Summary of transforms observed across multiple metabolic stability endpoints.')

    if cross_df is not None and len(cross_df) > 0:
        add()
        add(f'  Total cross-endpoint transforms: {len(cross_df)}')
        add()

        delta_cols = [c for c in cross_df.columns if '_delta' in c]
        pairs_cols = [c for c in cross_df.columns if '_pairs' in c]

        for _, row in cross_df.iterrows():
            t = row['transform']
            cat, desc = classify_transform(t)
            n_eps = row.get('num_endpoints', 0)
            add(f'  Transform: {t}')
            add(f'  Category: {cat}  |  Endpoints: {n_eps}')

            for dc in delta_cols:
                if pd.notna(row.get(dc)):
                    ep_label = dc.replace('_delta', '').replace('_', ' ').title()
                    pc = dc.replace('_delta', '_pairs')
                    n = int(row.get(pc, 0)) if pd.notna(row.get(pc)) else 0
                    add(f'    {ep_label:>25s}: delta = {row[dc]:+.4f}  (n={n})')
            add()
    else:
        add()
        add('  No cross-endpoint data available.')

    # ========================================================================
    # Section 7: Medchem Category Overview
    # ========================================================================
    add_section(7, 'MEDCHEM CATEGORY OVERVIEW')
    add('Aggregate statistics by medicinal chemistry transformation category.')

    all_cats = defaultdict(lambda: defaultdict(list))
    for endpoint_key, df in transforms.items():
        for _, row in df.iterrows():
            cat = row['category']
            all_cats[cat][endpoint_key].append({
                'mean_delta': row['mean_delta'],
                'num_pairs': row['num_pairs'],
            })

    # Sort categories by number of total transforms
    sorted_cats = sorted(
        all_cats.items(),
        key=lambda x: sum(len(v) for v in x[1].values()),
        reverse=True,
    )

    for cat, endpoints in sorted_cats:
        total_transforms = sum(len(v) for v in endpoints.values())
        if total_transforms < 3:
            continue

        add_subsection(f'{cat} ({total_transforms} transforms across endpoints)')

        for ep_key, items in endpoints.items():
            if ep_key not in ENDPOINTS:
                continue
            info = ENDPOINTS[ep_key]
            deltas = [x['mean_delta'] for x in items]
            pairs = [x['num_pairs'] for x in items]
            avg_delta = np.mean(deltas)
            med_delta = np.median(deltas)
            total_p = sum(pairs)
            n_beneficial = sum(1 for d in deltas if is_beneficial(d, ep_key)
                               and effect_magnitude(d, ep_key) != 'negligible')
            n_detrimental = sum(1 for d in deltas if is_detrimental(d, ep_key)
                                and effect_magnitude(d, ep_key) != 'negligible')
            n_neutral = len(deltas) - n_beneficial - n_detrimental

            add(f'  {info["short"]:>15s}: {len(items):>4d} transforms, '
                f'avg delta = {avg_delta:+.4f}, '
                f'median delta = {med_delta:+.4f}, '
                f'total pairs = {total_p:>6d}')
            add(f'  {"":>15s}  {n_beneficial} beneficial / {n_neutral} neutral / {n_detrimental} detrimental')

        add()

    # ========================================================================
    # Section 8: Key Takeaways
    # ========================================================================
    add_section(8, 'KEY TAKEAWAYS FOR MEDICINAL CHEMISTS')

    # Summarize the top multi-objective wins
    if multi_wins:
        clean_wins = [mw for mw in multi_wins if mw['num_detrimental'] == 0]
        add('  RECOMMENDED TRANSFORMATIONS (multi-endpoint improvement, no trade-offs):')
        add()
        if clean_wins:
            for item in clean_wins[:10]:
                eps_str = ', '.join(ENDPOINTS[ep]['short'] for ep, _ in item['beneficial_endpoints'])
                add(f'    * {item["transform"]}')
                add(f'      Improves: {eps_str}')
                add(f'      Category: {item["category"]}')
                add()
        else:
            add('    No transforms found that improve multiple endpoints without trade-offs.')
            add('    Consider the multi-objective wins in Section 2 which have minor trade-offs.')
            add()

    # Summarize the highest-risk transforms
    if high_risks:
        add('  TRANSFORMS TO AVOID (worsen 2+ ADME properties):')
        add()
        for item in high_risks[:10]:
            eps_str = ', '.join(ENDPOINTS[ep]['short'] for ep, _, _ in item['detrimental'])
            add(f'    ! {item["transform"]}')
            add(f'      Worsens: {eps_str}')
            add()

    # General tips
    add('  GENERAL OPTIMIZATION TIPS:')
    add()
    add('    1. Halogen swaps (Cl -> F) generally show favorable metabolic stability')
    add('       profiles but effects on CYP inhibition should be monitored.')
    add()
    add('    2. Chain truncation (ethyl -> methyl, iPr -> methyl) tends to improve')
    add('       metabolic stability by reducing lipophilicity and soft spots.')
    add()
    add('    3. Ring modifications (phenyl -> pyridine) can improve metabolic stability')
    add('       but may introduce new CYP interactions.')
    add()
    add('    4. Always check for conflicting effects (Section 5) when optimizing')
    add('       a single endpoint to avoid inadvertently worsening another.')
    add()
    add('    5. Transforms with high pair counts (n >= 10) are more reliable than')
    add('       those near the minimum threshold.')
    add()

    add('=' * 80)
    add('END OF REPORT')
    add('=' * 80)

    return '\n'.join(lines)


def main():
    logger.info("Generating medicinal chemistry insights...")

    # Load data
    transforms = load_all_transforms()
    cross_df = load_cross_endpoint()

    if not transforms:
        logger.error("No transform data loaded. Exiting.")
        return

    # Generate report
    report = generate_report(transforms, cross_df)

    # Write report
    output_file = REPORTS_DIR / "medchem_insights.txt"
    with open(output_file, 'w') as f:
        f.write(report)

    logger.info(f"Report saved to: {output_file}")
    logger.info(f"Report size: {len(report):,} characters, {report.count(chr(10)):,} lines")


if __name__ == '__main__':
    main()
