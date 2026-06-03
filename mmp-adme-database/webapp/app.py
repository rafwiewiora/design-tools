"""MMP-ADME Explorer - Web interface for MMP analysis and ADME prediction."""

import json
import os
import pickle
import sqlite3
import time
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdMMPA
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import DataStructs

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.parent
MMP_DIR = BASE_DIR / 'data' / 'mmp_databases'
MODEL_DIR = BASE_DIR / 'models'

# ---------------------------------------------------------------------------
# Endpoint configuration
# ---------------------------------------------------------------------------
ENDPOINTS = {
    'cyp3a4_binary': {
        'label': 'CYP3A4 Inhibition', 'type': 'classification',
        'best_model': 'lightgbm', 'metric_value': 0.917, 'metric': 'AUC',
        'good_direction': 'low',
        'description': 'CYP3A4 metabolizes ~50% of drugs',
    },
    'cyp1a2_binary': {
        'label': 'CYP1A2 Inhibition', 'type': 'classification',
        'best_model': 'lightgbm', 'metric_value': 0.942, 'metric': 'AUC',
        'good_direction': 'low',
        'description': 'CYP1A2 metabolizes caffeine, theophylline',
    },
    'cyp2c9_binary': {
        'label': 'CYP2C9 Inhibition', 'type': 'classification',
        'best_model': 'lightgbm', 'metric_value': 0.908, 'metric': 'AUC',
        'good_direction': 'low',
        'description': 'CYP2C9 metabolizes warfarin, NSAIDs',
    },
    'cyp2c19_binary': {
        'label': 'CYP2C19 Inhibition', 'type': 'classification',
        'best_model': 'lightgbm', 'metric_value': 0.903, 'metric': 'AUC',
        'good_direction': 'low',
        'description': 'CYP2C19 metabolizes clopidogrel, PPIs',
    },
    'cyp2d6_binary': {
        'label': 'CYP2D6 Inhibition', 'type': 'classification',
        'best_model': 'xgboost', 'metric_value': 0.891, 'metric': 'AUC',
        'good_direction': 'low',
        'description': 'CYP2D6 metabolizes ~25% of drugs',
    },
    'hlm_binary': {
        'label': 'HLM Stability', 'type': 'classification',
        'best_model': 'xgboost', 'metric_value': 0.876, 'metric': 'AUC',
        'good_direction': 'high',
        'description': 'Human liver microsome metabolic stability',
    },
    'cyp3a4_pic50': {
        'label': 'CYP3A4 pIC50', 'type': 'regression',
        'best_model': 'xgboost', 'metric_value': 0.575, 'metric': 'R²',
        'good_direction': 'low',
        'description': 'CYP3A4 inhibition potency',
    },
    'cyp2c9_pic50': {
        'label': 'CYP2C9 pIC50', 'type': 'regression',
        'best_model': 'lightgbm', 'metric_value': 0.488, 'metric': 'R²',
        'good_direction': 'low',
        'description': 'CYP2C9 inhibition potency',
    },
    'cyp2c19_pic50': {
        'label': 'CYP2C19 pIC50', 'type': 'regression',
        'best_model': 'lightgbm', 'metric_value': 0.400, 'metric': 'R²',
        'good_direction': 'low',
        'description': 'CYP2C19 inhibition potency',
    },
    'cyp2d6_pic50': {
        'label': 'CYP2D6 pIC50', 'type': 'regression',
        'best_model': 'lightgbm', 'metric_value': 0.583, 'metric': 'R²',
        'good_direction': 'low',
        'description': 'CYP2D6 inhibition potency',
    },
    'microsomal_clint': {
        'label': 'Microsomal CLint', 'type': 'regression',
        'best_model': 'lightgbm', 'metric_value': 0.618, 'metric': 'R²',
        'good_direction': 'low',
        'description': 'Microsomal intrinsic clearance (lower = more stable)',
    },
    'hepatocyte_clint': {
        'label': 'Hepatocyte CLint', 'type': 'regression',
        'best_model': 'xgboost', 'metric_value': 0.528, 'metric': 'R²',
        'good_direction': 'low',
        'description': 'Hepatocyte intrinsic clearance (lower = more stable)',
    },
}

# MMP databases include extra endpoints beyond the ML models
MMP_ENDPOINT_META = {
    'cyp3a4_binary': {'label': 'CYP3A4 Inhib.', 'beneficial_dir': 'negative'},
    'cyp3a4_pic50': {'label': 'CYP3A4 pIC50', 'beneficial_dir': 'negative'},
    'cyp1a2_binary': {'label': 'CYP1A2 Inhib.', 'beneficial_dir': 'negative'},
    'cyp2c9_binary': {'label': 'CYP2C9 Inhib.', 'beneficial_dir': 'negative'},
    'cyp2c9_pic50': {'label': 'CYP2C9 pIC50', 'beneficial_dir': 'negative'},
    'cyp2c19_binary': {'label': 'CYP2C19 Inhib.', 'beneficial_dir': 'negative'},
    'cyp2c19_pic50': {'label': 'CYP2C19 pIC50', 'beneficial_dir': 'negative'},
    'cyp2d6_binary': {'label': 'CYP2D6 Inhib.', 'beneficial_dir': 'negative'},
    'cyp2d6_pic50': {'label': 'CYP2D6 pIC50', 'beneficial_dir': 'negative'},
    'microsomal_clint': {'label': 'Micro. CLint', 'beneficial_dir': 'negative'},
    'microsomal_t12': {'label': 'Micro. t½', 'beneficial_dir': 'positive'},
    'microsomal_human_binary': {'label': 'HLM Stable', 'beneficial_dir': 'positive'},
    'hepatocyte_clint': {'label': 'Hep. CLint', 'beneficial_dir': 'negative'},
    'hepatocyte_t12': {'label': 'Hep. t½', 'beneficial_dir': 'positive'},
}

# ---------------------------------------------------------------------------
# Global data stores
# ---------------------------------------------------------------------------
_transforms_by_endpoint = {}   # {endpoint: DataFrame}
_fragment_index = {}           # {canonical_frag: [(endpoint, to_frag, transform, stats)]}
_models = {}                   # Lazy-loaded ML models
_canon_cache = {}              # Fragment canonicalization cache


def _canonical_fragment(smi):
    """Canonicalize a fragment SMILES (with [*:1] attachment points)."""
    if smi in _canon_cache:
        return _canon_cache[smi]
    mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        _canon_cache[smi] = smi
        return smi
    try:
        Chem.SanitizeMol(mol)
        result = Chem.MolToSmiles(mol)
    except Exception:
        result = smi
    _canon_cache[smi] = result
    return result


CACHE_DIR = Path(__file__).parent / '.cache'
CACHE_DIR.mkdir(exist_ok=True)
INDEX_CACHE = CACHE_DIR / 'fragment_index.pkl'


def _db_mtime():
    """Get the latest modification time of analysis.db files."""
    mtimes = [f.stat().st_mtime for f in MMP_DIR.glob('*_analysis.db')]
    return max(mtimes) if mtimes else 0


def load_transforms():
    """Load all transforms from analysis.db files and build fragment index."""
    global _fragment_index, _canon_cache
    t0 = time.time()

    # Try loading cached index
    if INDEX_CACHE.exists():
        cache_mtime = INDEX_CACHE.stat().st_mtime
        if cache_mtime > _db_mtime():
            logger.info("Loading cached fragment index...")
            with open(INDEX_CACHE, 'rb') as f:
                cached = pickle.load(f)
            _fragment_index.update(cached['fragment_index'])
            _canon_cache.update(cached['canon_cache'])
            # Still need to load DataFrames for the transforms endpoint
            for db_path in sorted(MMP_DIR.glob('*_analysis.db')):
                endpoint = db_path.stem.replace('_analysis', '')
                try:
                    conn = sqlite3.connect(str(db_path))
                    df = pd.read_sql('SELECT * FROM transforms', conn)
                    conn.close()
                    parts = df['transform'].str.split('>>', n=1, expand=True)
                    df['from_frag'] = parts[0]
                    df['to_frag'] = parts[1] if 1 in parts.columns else ''
                    _transforms_by_endpoint[endpoint] = df
                except Exception:
                    pass
            logger.info(f"Loaded from cache in {time.time()-t0:.1f}s "
                        f"({len(_fragment_index)} from-fragments)")
            return

    logger.info("Loading transform databases...")
    all_from_frags = set()

    for db_path in sorted(MMP_DIR.glob('*_analysis.db')):
        endpoint = db_path.stem.replace('_analysis', '')
        try:
            conn = sqlite3.connect(str(db_path))
            df = pd.read_sql('SELECT * FROM transforms', conn)
            conn.close()
        except Exception as e:
            logger.warning(f"  Failed to load {endpoint}: {e}")
            continue

        if df.empty:
            continue

        parts = df['transform'].str.split('>>', n=1, expand=True)
        df['from_frag'] = parts[0]
        df['to_frag'] = parts[1] if 1 in parts.columns else ''
        _transforms_by_endpoint[endpoint] = df

        all_from_frags.update(df['from_frag'].unique())
        logger.info(f"  {endpoint}: {len(df)} transforms")

    # Canonicalize all unique from-fragments
    logger.info(f"Canonicalizing {len(all_from_frags)} unique fragments...")
    for frag in all_from_frags:
        _canonical_fragment(frag)

    # Build fragment index
    for endpoint, df in _transforms_by_endpoint.items():
        for _, row in df.iterrows():
            canon_from = _canonical_fragment(row['from_frag'])
            canon_to = _canonical_fragment(row['to_frag']) if row['to_frag'] else ''
            entry = (
                endpoint,
                canon_to,
                row['transform'],
                {
                    'num_pairs': int(row['num_pairs']),
                    'mean_delta': float(row['mean_delta']),
                    'std_delta': float(row.get('std_delta', 0) or 0),
                },
            )
            _fragment_index.setdefault(canon_from, []).append(entry)

    # Save cache
    with open(INDEX_CACHE, 'wb') as f:
        pickle.dump({'fragment_index': dict(_fragment_index),
                     'canon_cache': dict(_canon_cache)}, f)
    logger.info(f"Fragment index: {len(_fragment_index)} unique from-fragments, "
                f"built in {time.time()-t0:.1f}s (cached for next startup)")


# ---------------------------------------------------------------------------
# Feature generation (mirrors 09_build_adme_models.py)
# ---------------------------------------------------------------------------

def smiles_to_features(smiles):
    """Generate Morgan FP + RDKit descriptors + MACCS keys feature vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Morgan fingerprint (2048-bit, radius 2)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    fp_arr = np.zeros(2048, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, fp_arr)

    # RDKit descriptors
    desc = [
        Descriptors.MolWt(mol), Descriptors.MolLogP(mol),
        Descriptors.NumHAcceptors(mol), Descriptors.NumHDonors(mol),
        Descriptors.TPSA(mol), Descriptors.NumRotatableBonds(mol),
        Descriptors.RingCount(mol), Descriptors.NumAromaticRings(mol),
        mol.GetNumHeavyAtoms(), Descriptors.FractionCSP3(mol),
        Descriptors.NumHeteroatoms(mol), Descriptors.MolMR(mol),
        Descriptors.NumAliphaticRings(mol), Descriptors.NumSaturatedRings(mol),
        Descriptors.NumAromaticHeterocycles(mol), Descriptors.NHOHCount(mol),
        Descriptors.NOCount(mol), Descriptors.NumRadicalElectrons(mol),
        Descriptors.NumValenceElectrons(mol), Descriptors.LabuteASA(mol),
        Descriptors.BalabanJ(mol) if Descriptors.RingCount(mol) > 0 else 0,
        Descriptors.BertzCT(mol), Descriptors.Chi0n(mol),
        Descriptors.Chi1n(mol), Descriptors.HallKierAlpha(mol),
        Descriptors.Kappa1(mol), Descriptors.Kappa2(mol),
        Descriptors.MaxPartialCharge(mol), Descriptors.MinPartialCharge(mol),
    ]

    # MACCS keys (167-bit)
    maccs = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
    maccs_arr = np.zeros(167, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(maccs, maccs_arr)

    # Combine all
    features = np.concatenate([fp_arr, np.array(desc, dtype=np.float32), maccs_arr])
    # Replace NaN/inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features.reshape(1, -1)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def get_model(endpoint):
    """Lazy-load a model for the given endpoint."""
    if endpoint in _models:
        return _models[endpoint]
    cfg = ENDPOINTS.get(endpoint)
    if cfg is None:
        return None
    model_file = MODEL_DIR / f"{endpoint}_{cfg['best_model']}.pkl"
    if not model_file.exists():
        return None
    with open(model_file, 'rb') as f:
        obj = pickle.load(f)
    # Models are saved as dicts with 'model' key
    if isinstance(obj, dict) and 'model' in obj:
        model = obj['model']
    else:
        model = obj
    _models[endpoint] = model
    logger.info(f"Loaded model: {model_file.name}")
    return model


# ---------------------------------------------------------------------------
# SVG generation
# ---------------------------------------------------------------------------

def mol_to_svg(smiles_or_mol, width=350, height=250, highlight_atoms=None):
    """Render molecule as SVG string."""
    if isinstance(smiles_or_mol, str):
        mol = Chem.MolFromSmiles(smiles_or_mol)
    else:
        mol = smiles_or_mol
    if mol is None:
        return None
    try:
        AllChem.Compute2DCoords(mol)
    except Exception:
        pass
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.bondLineWidth = 1.5
    if highlight_atoms:
        drawer.DrawMolecule(mol, highlightAtoms=highlight_atoms)
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def fragment_to_svg(smiles, width=150, height=120):
    """Render a fragment SMILES as SVG."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        AllChem.Compute2DCoords(mol)
    except Exception:
        return None
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.bondLineWidth = 1.2
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


# ---------------------------------------------------------------------------
# Molecular properties
# ---------------------------------------------------------------------------

def compute_properties(smiles):
    """Compute basic molecular properties."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    return {
        'MW': round(Descriptors.MolWt(mol), 1),
        'LogP': round(Descriptors.MolLogP(mol), 2),
        'HBA': Descriptors.NumHAcceptors(mol),
        'HBD': Descriptors.NumHDonors(mol),
        'TPSA': round(Descriptors.TPSA(mol), 1),
        'RotBonds': Descriptors.NumRotatableBonds(mol),
        'Rings': Descriptors.RingCount(mol),
        'HeavyAtoms': mol.GetNumHeavyAtoms(),
        'Fsp3': round(Descriptors.FractionCSP3(mol), 2),
    }


# ---------------------------------------------------------------------------
# Fragmentation
# ---------------------------------------------------------------------------

def _raw_fragmentations(smiles):
    """Run rdMMPA.FragmentMol and return raw (core_mol, chains_mol) tuples."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ()
    try:
        frags = rdMMPA.FragmentMol(mol, minCuts=1, maxCuts=1, maxCutBonds=20,
                                    pattern="[#6+0;!$(*=,#[!#6])]!@!=!#[*]")
    except Exception:
        frags = ()
    if not frags:
        try:
            frags = rdMMPA.FragmentMol(mol, minCuts=1, maxCuts=1, maxCutBonds=20)
        except Exception:
            frags = ()
    return frags


def fragment_molecule(smiles):
    """Fragment a molecule and return list of fragment info dicts."""
    frags = _raw_fragmentations(smiles)
    results = []
    seen = set()

    for core_mol, chains_mol in frags:
        if chains_mol is None:
            continue
        chains_smi = Chem.MolToSmiles(chains_mol)
        parts = chains_smi.split('.')
        for part in parts:
            if '[*:1]' not in part:
                continue
            canon = _canonical_fragment(part)
            if canon in seen:
                continue
            seen.add(canon)
            core_smi = Chem.MolToSmiles(core_mol) if core_mol else ''
            results.append({
                'core': core_smi,
                'variable': part,
                'canonical': canon,
            })

    return results


def _build_frag_to_core(smiles):
    """Build a mapping from canonical R-group fragment to its corresponding core.

    For each single-bond fragmentation, the chains mol has two dot-separated
    pieces.  One is the R-group (contains [*:1]), the other is the core.
    """
    frags = _raw_fragmentations(smiles)
    frag_to_core = {}
    for core_mol, chains_mol in frags:
        if chains_mol is None:
            continue
        chains_smi = Chem.MolToSmiles(chains_mol)
        parts = chains_smi.split('.')
        # Identify parts that carry [*:1]
        star_parts = [(i, p) for i, p in enumerate(parts) if '[*:1]' in p]
        for idx, part in star_parts:
            canon = _canonical_fragment(part)
            if canon in frag_to_core:
                continue
            # Core = all other parts (for single cut there should be exactly one other)
            core_parts = [p for j, p in enumerate(parts) if j != idx]
            if core_parts:
                frag_to_core[canon] = '.'.join(core_parts)
    return frag_to_core


def _combine_at_attachment(core_smi, frag_smi):
    """Combine a core SMILES with a fragment SMILES at their [*:1] atoms."""
    core = Chem.MolFromSmiles(core_smi, sanitize=False)
    frag = Chem.MolFromSmiles(frag_smi, sanitize=False)
    if core is None or frag is None:
        return None
    try:
        Chem.SanitizeMol(core)
        Chem.SanitizeMol(frag)
    except Exception:
        return None

    combo = Chem.CombineMols(core, frag)
    emol = Chem.RWMol(combo)

    # Find [*:1] dummy atoms (atomic num 0, map num 1)
    dummies = []
    for atom in emol.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() == 1:
            dummies.append(atom.GetIdx())
    if len(dummies) != 2:
        return None

    d1, d2 = dummies
    n1_list = list(emol.GetAtomWithIdx(d1).GetNeighbors())
    n2_list = list(emol.GetAtomWithIdx(d2).GetNeighbors())
    if not n1_list or not n2_list:
        return None

    emol.AddBond(n1_list[0].GetIdx(), n2_list[0].GetIdx(), Chem.BondType.SINGLE)
    # Remove dummies (higher index first to keep indices valid)
    for idx in sorted(dummies, reverse=True):
        emol.RemoveAtom(idx)

    try:
        Chem.SanitizeMol(emol)
        return Chem.MolToSmiles(emol)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Transform matching
# ---------------------------------------------------------------------------

def find_matching_transforms(fragments, min_pairs=3, top_n=50):
    """Given fragment list from fragment_molecule, find matching transforms."""
    matches = []
    seen = set()

    for frag_info in fragments:
        canon = frag_info['canonical']
        entries = _fragment_index.get(canon, [])

        for endpoint, to_frag, transform, stats in entries:
            if stats['num_pairs'] < min_pairs:
                continue
            key = (endpoint, transform)
            if key in seen:
                continue
            seen.add(key)

            meta = MMP_ENDPOINT_META.get(endpoint, {})
            beneficial_dir = meta.get('beneficial_dir', 'negative')
            delta = stats['mean_delta']
            if abs(delta) < 0.01:
                effect = 'neutral'
            elif (beneficial_dir == 'negative' and delta < 0) or \
                 (beneficial_dir == 'positive' and delta > 0):
                effect = 'beneficial'
            else:
                effect = 'detrimental'

            matches.append({
                'endpoint': endpoint,
                'endpoint_label': meta.get('label', endpoint),
                'from_frag': canon,
                'to_frag': to_frag,
                'transform': transform,
                'num_pairs': stats['num_pairs'],
                'mean_delta': round(delta, 4),
                'std_delta': round(stats['std_delta'], 4),
                'confidence': round(stats['num_pairs'] / (1 + stats['std_delta']), 1),
                'effect': effect,
            })

    # Sort by confidence
    matches.sort(key=lambda x: x['confidence'], reverse=True)
    return matches[:top_n * 20]  # generous limit, frontend will organize


def group_transforms_cross_endpoint(matches):
    """Group matched transforms by (from_frag, to_frag) and show cross-endpoint effects."""
    grouped = {}
    for m in matches:
        key = (m['from_frag'], m['to_frag'])
        if key not in grouped:
            grouped[key] = {
                'from_frag': m['from_frag'],
                'to_frag': m['to_frag'],
                'endpoints': [],
                'total_pairs': 0,
                'total_confidence': 0,
                'beneficial_count': 0,
                'detrimental_count': 0,
            }
        g = grouped[key]
        g['endpoints'].append({
            'endpoint': m['endpoint'],
            'label': m['endpoint_label'],
            'mean_delta': m['mean_delta'],
            'num_pairs': m['num_pairs'],
            'effect': m['effect'],
        })
        g['total_pairs'] += m['num_pairs']
        g['total_confidence'] += m['confidence']
        if m['effect'] == 'beneficial':
            g['beneficial_count'] += 1
        elif m['effect'] == 'detrimental':
            g['detrimental_count'] += 1

    # Sort by total confidence
    result = sorted(grouped.values(), key=lambda x: x['total_confidence'], reverse=True)
    return result[:500]


# ---------------------------------------------------------------------------
# MMP pair search via SQLite
# ---------------------------------------------------------------------------

def search_mmps_exact(smiles):
    """Search all analysis.db files for exact molecule matches."""
    canon = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    results = {}

    for db_path in sorted(MMP_DIR.glob('*_analysis.db')):
        endpoint = db_path.stem.replace('_analysis', '')
        try:
            conn = sqlite3.connect(str(db_path))
            df = pd.read_sql(
                "SELECT smiles_1, smiles_2, variable_1, variable_2, "
                "delta, transform FROM pairs WHERE smiles_1 = ? OR smiles_2 = ? LIMIT 200",
                conn, params=(canon, canon)
            )
            conn.close()
        except Exception:
            continue

        if df.empty:
            continue

        # Orient so query is always smiles_1
        mask = df['smiles_2'] == canon
        if mask.any():
            flipped = df.loc[mask].copy()
            flipped[['smiles_1', 'smiles_2']] = flipped[['smiles_2', 'smiles_1']].values
            flipped[['variable_1', 'variable_2']] = flipped[['variable_2', 'variable_1']].values
            flipped['delta'] = -flipped['delta']
            df.loc[mask] = flipped

        results[endpoint] = df.to_dict('records')[:50]

    return results


# ---------------------------------------------------------------------------
# ADME prediction
# ---------------------------------------------------------------------------

def predict_adme(smiles):
    """Predict ADME properties for a molecule using best ML models."""
    features = smiles_to_features(smiles)
    if features is None:
        return {}

    predictions = {}
    for endpoint, cfg in ENDPOINTS.items():
        model = get_model(endpoint)
        if model is None:
            continue

        try:
            if cfg['type'] == 'classification':
                proba = model.predict_proba(features)[0]
                pred_class = int(proba[1] > 0.5)
                predictions[endpoint] = {
                    'label': cfg['label'],
                    'type': 'classification',
                    'probability': round(float(proba[1]), 3),
                    'prediction': pred_class,
                    'good_direction': cfg['good_direction'],
                    'model_metric': f"{cfg['metric']}={cfg['metric_value']}",
                    'description': cfg['description'],
                }
            else:
                pred = model.predict(features)[0]
                predictions[endpoint] = {
                    'label': cfg['label'],
                    'type': 'regression',
                    'value': round(float(pred), 3),
                    'good_direction': cfg['good_direction'],
                    'model_metric': f"{cfg['metric']}={cfg['metric_value']}",
                    'description': cfg['description'],
                }
        except Exception as e:
            logger.warning(f"Prediction failed for {endpoint}: {e}")

    return predictions


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """Full molecule analysis: SVG, properties, predictions, MMPs, design ideas."""
    data = request.get_json()
    smiles = data.get('smiles', '').strip()

    if not smiles:
        return jsonify({'error': 'No SMILES provided'}), 400

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return jsonify({'error': f'Invalid SMILES: {smiles}'}), 400

    canonical = Chem.MolToSmiles(mol)

    # Generate SVG
    svg = mol_to_svg(canonical)

    # Molecular properties
    props = compute_properties(canonical)

    # ADME predictions
    predictions = predict_adme(canonical)

    # Fragment molecule
    fragments = fragment_molecule(canonical)

    # Build from_frag -> core mapping for product generation
    frag_to_core = _build_frag_to_core(canonical)

    # Find matching transforms (design ideas)
    matches = find_matching_transforms(fragments, min_pairs=2)
    design_ideas = group_transforms_cross_endpoint(matches)

    # Add SVGs and product molecules for ALL returned design ideas
    for idea in design_ideas[:200]:
        idea['from_svg'] = fragment_to_svg(idea['from_frag'], 130, 100)
        idea['to_svg'] = fragment_to_svg(idea['to_frag'], 130, 100)
        # Generate product molecule by applying transform
        core = frag_to_core.get(idea['from_frag'])
        if core:
            product = _combine_at_attachment(core, idea['to_frag'])
            if product:
                idea['product_smiles'] = product
                idea['product_svg'] = mol_to_svg(product, 220, 160)

    # Search for exact MMP matches
    mmp_pairs = search_mmps_exact(canonical)
    mmp_summary = {}
    for ep, pairs in mmp_pairs.items():
        meta = MMP_ENDPOINT_META.get(ep, {})
        mmp_summary[ep] = {
            'label': meta.get('label', ep),
            'num_pairs': len(pairs),
            'pairs': pairs[:20],
        }

    # Fragment SVGs
    frag_data = []
    for f in fragments[:20]:
        frag_data.append({
            'variable': f['variable'],
            'canonical': f['canonical'],
            'svg': fragment_to_svg(f['canonical'], 130, 100),
            'num_transforms': len(_fragment_index.get(f['canonical'], [])),
        })

    return jsonify({
        'canonical': canonical,
        'svg': svg,
        'properties': props,
        'predictions': predictions,
        'fragments': frag_data,
        'design_ideas': design_ideas[:200],
        'mmp_pairs': mmp_summary,
        'num_fragments': len(fragments),
        'num_design_ideas': len(design_ideas),
    })


@app.route('/api/mol_svg', methods=['POST'])
def get_mol_svg():
    """Get SVG for a SMILES string (for live preview)."""
    data = request.get_json()
    smiles = data.get('smiles', '').strip()
    if not smiles:
        return jsonify({'svg': None})
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return jsonify({'svg': None})
    canonical = Chem.MolToSmiles(mol)
    svg = mol_to_svg(canonical, 300, 220)
    return jsonify({'svg': svg, 'canonical': canonical})


@app.route('/api/transforms/<endpoint>')
def get_transforms(endpoint):
    """Get top transforms for an endpoint."""
    df = _transforms_by_endpoint.get(endpoint)
    if df is None:
        return jsonify({'error': f'Unknown endpoint: {endpoint}'}), 404

    min_pairs = request.args.get('min_pairs', 5, type=int)
    top_n = request.args.get('top_n', 50, type=int)
    sort_by = request.args.get('sort', 'num_pairs')

    filtered = df[df['num_pairs'] >= min_pairs].copy()
    if sort_by == 'abs_delta':
        filtered['_sort'] = filtered['mean_delta'].abs()
        filtered = filtered.sort_values('_sort', ascending=False)
    else:
        filtered = filtered.sort_values(sort_by, ascending=False)

    result = []
    for _, row in filtered.head(top_n).iterrows():
        from_frag = row['from_frag']
        to_frag = row['to_frag']
        result.append({
            'transform': row['transform'],
            'from_frag': from_frag,
            'to_frag': to_frag,
            'num_pairs': int(row['num_pairs']),
            'mean_delta': round(float(row['mean_delta']), 4),
            'std_delta': round(float(row.get('std_delta', 0) or 0), 4),
            'from_svg': fragment_to_svg(from_frag, 120, 90),
            'to_svg': fragment_to_svg(to_frag, 120, 90),
        })

    meta = MMP_ENDPOINT_META.get(endpoint, {})
    return jsonify({
        'endpoint': endpoint,
        'label': meta.get('label', endpoint),
        'beneficial_dir': meta.get('beneficial_dir', 'negative'),
        'total_transforms': len(df),
        'transforms': result,
    })


@app.route('/api/endpoints')
def list_endpoints():
    """List all available MMP endpoints."""
    result = []
    for ep, meta in MMP_ENDPOINT_META.items():
        df = _transforms_by_endpoint.get(ep)
        result.append({
            'endpoint': ep,
            'label': meta['label'],
            'beneficial_dir': meta['beneficial_dir'],
            'num_transforms': len(df) if df is not None else 0,
        })
    return jsonify(result)


@app.route('/api/compare', methods=['POST'])
def compare_molecules():
    """Compare ADME predictions for two molecules."""
    data = request.get_json()
    smiles1 = data.get('smiles1', '').strip()
    smiles2 = data.get('smiles2', '').strip()

    results = {}
    for label, smi in [('mol1', smiles1), ('mol2', smiles2)]:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return jsonify({'error': f'Invalid SMILES: {smi}'}), 400
        canonical = Chem.MolToSmiles(mol)
        results[label] = {
            'canonical': canonical,
            'svg': mol_to_svg(canonical, 250, 180),
            'properties': compute_properties(canonical),
            'predictions': predict_adme(canonical),
        }

    return jsonify(results)


@app.route('/api/predict', methods=['POST'])
def quick_predict():
    """Quick ADME predictions only (no MMP analysis)."""
    data = request.get_json()
    smiles = data.get('smiles', '').strip()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return jsonify({'error': f'Invalid SMILES: {smiles}'}), 400
    canonical = Chem.MolToSmiles(mol)
    return jsonify({
        'canonical': canonical,
        'svg': mol_to_svg(canonical, 250, 180),
        'properties': compute_properties(canonical),
        'predictions': predict_adme(canonical),
    })


@app.route('/api/fragment_transforms', methods=['POST'])
def fragment_transforms():
    """Get all transforms for a specific R-group fragment."""
    data = request.get_json()
    fragment = data.get('fragment', '').strip()
    min_pairs = data.get('min_pairs', 2)
    sort_by = data.get('sort', 'confidence')  # confidence, abs_delta, num_pairs
    sort_dir = data.get('direction', 'desc')  # asc, desc

    canon = _canonical_fragment(fragment)
    entries = _fragment_index.get(canon, [])

    results = []
    for endpoint, to_frag, transform, stats in entries:
        if stats['num_pairs'] < min_pairs:
            continue
        meta = MMP_ENDPOINT_META.get(endpoint, {})
        beneficial_dir = meta.get('beneficial_dir', 'negative')
        delta = stats['mean_delta']
        if abs(delta) < 0.01:
            effect = 'neutral'
        elif (beneficial_dir == 'negative' and delta < 0) or \
             (beneficial_dir == 'positive' and delta > 0):
            effect = 'beneficial'
        else:
            effect = 'detrimental'

        results.append({
            'endpoint': endpoint,
            'endpoint_label': meta.get('label', endpoint),
            'to_frag': to_frag,
            'to_svg': fragment_to_svg(to_frag, 120, 90),
            'transform': transform,
            'num_pairs': stats['num_pairs'],
            'mean_delta': round(delta, 4),
            'std_delta': round(stats['std_delta'], 4),
            'confidence': round(stats['num_pairs'] / (1 + stats['std_delta']), 1),
            'effect': effect,
        })

    # Sort
    reverse = sort_dir == 'desc'
    if sort_by == 'abs_delta':
        results.sort(key=lambda x: abs(x['mean_delta']), reverse=reverse)
    elif sort_by == 'num_pairs':
        results.sort(key=lambda x: x['num_pairs'], reverse=reverse)
    elif sort_by == 'mean_delta':
        results.sort(key=lambda x: x['mean_delta'], reverse=reverse)
    else:
        results.sort(key=lambda x: x['confidence'], reverse=reverse)

    return jsonify({
        'fragment': canon,
        'from_svg': fragment_to_svg(canon, 140, 110),
        'total': len(results),
        'transforms': results[:200],
    })


def _enumerate_attachment_points(smiles):
    """Given a molecule SMILES without [*:1], return all canonical fragment
    SMILES with [*:1] attached at each possible heavy atom position."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    results = set()
    for atom in mol.GetAtoms():
        emol = Chem.RWMol(Chem.MolFromSmiles(smiles))
        idx = atom.GetIdx()
        dummy_idx = emol.AddAtom(Chem.Atom(0))  # atom 0 = *
        emol.GetAtomWithIdx(dummy_idx).SetAtomMapNum(1)
        emol.AddBond(idx, dummy_idx, Chem.BondType.SINGLE)
        try:
            Chem.SanitizeMol(emol)
            smi = Chem.MolToSmiles(emol)
            results.add(smi)
        except Exception:
            pass
    return list(results)


def _smarts_match_fragments(pattern, fragment_smiles_set):
    """Return the subset of canonical fragment SMILES that match a SMARTS pattern."""
    matched = set()
    for frag_smi in fragment_smiles_set:
        mol = Chem.MolFromSmiles(frag_smi, sanitize=False)
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue
        if mol.HasSubstructMatch(pattern):
            matched.add(frag_smi)
    return matched


def _is_smarts_query(fragment):
    """Heuristic: detect whether a query string is SMARTS rather than SMILES."""
    smarts_chars = {'#', '~', '!', '&', ';', ',', '$'}
    # Check for SMARTS-specific characters (excluding '#' inside ring closures)
    for ch in fragment:
        if ch in smarts_chars:
            return True
    # Bracket atom queries like [#6], [!#7], [R], [r5] etc.
    import re
    if re.search(r'\[#\d', fragment) or re.search(r'\[!\w', fragment):
        return True
    return False


@app.route('/api/search_transforms_by_fragment', methods=['POST'])
def search_transforms_by_fragment():
    """Search transforms where a drawn fragment appears on either side.

    Supports three input modes:
    - SMILES with [*:1]: exact match on canonical fragment
    - SMILES without attachment: enumerate all [*:1] positions and match any
    - SMARTS: substructure match against all fragments in the index
    """
    data = request.get_json()
    fragment = data.get('fragment', '').strip()
    min_pairs = data.get('min_pairs', 3)
    sort_by = data.get('sort', 'num_pairs')
    sort_dir = data.get('direction', 'desc')
    endpoint_filter = data.get('endpoint', None)

    is_smarts = False
    has_attachment = '[*:1]' in fragment or '*' in fragment

    # Try SMILES first, fall back to SMARTS
    if has_attachment:
        mol = Chem.MolFromSmiles(fragment, sanitize=False)
        if mol is None:
            return jsonify({'error': f'Invalid fragment: {fragment}'}), 400
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        query_canons = {Chem.MolToSmiles(mol)}
        query_display = Chem.MolToSmiles(mol)
    elif _is_smarts_query(fragment) or Chem.MolFromSmiles(fragment) is None:
        # Try as SMARTS
        pattern = Chem.MolFromSmarts(fragment)
        if pattern is None:
            return jsonify({'error': f'Invalid SMILES/SMARTS: {fragment}'}), 400
        is_smarts = True
        # Collect all unique fragment SMILES from the index
        all_frags = set(_fragment_index.keys())
        query_canons = _smarts_match_fragments(pattern, all_frags)
        if not query_canons:
            return jsonify({
                'query': fragment, 'query_svg': None,
                'is_smarts': True, 'has_attachment': False,
                'num_variants': 0, 'total': 0, 'transforms': [],
            })
        query_display = fragment
        logger.info(f"SMARTS '{fragment}' matched {len(query_canons)} fragments")
    else:
        # SMILES without attachment point -- enumerate all positions
        mol = Chem.MolFromSmiles(fragment)
        query_canons = set()
        for variant in _enumerate_attachment_points(fragment):
            query_canons.add(_canonical_fragment(variant))
        if not query_canons:
            return jsonify({'error': f'Could not generate attachment points for: {fragment}'}), 400
        query_display = Chem.MolToSmiles(mol)

    results = []
    endpoints_to_search = [endpoint_filter] if endpoint_filter else list(_transforms_by_endpoint.keys())

    for ep in endpoints_to_search:
        df = _transforms_by_endpoint.get(ep)
        if df is None:
            continue
        # Search both from_frag and to_frag columns
        mask = df['from_frag'].apply(lambda f: _canonical_fragment(f) in query_canons) | \
               df['to_frag'].apply(lambda f: _canonical_fragment(f) in query_canons)
        matched = df[mask & (df['num_pairs'] >= min_pairs)]

        meta = MMP_ENDPOINT_META.get(ep, {})
        for _, row in matched.iterrows():
            from_f = row['from_frag']
            to_f = row['to_frag']
            canon_from = _canonical_fragment(from_f)
            canon_to = _canonical_fragment(to_f)
            # Determine which side matched
            from_match = canon_from in query_canons
            to_match = canon_to in query_canons
            if from_match:
                match_side = 'from'
            elif to_match:
                match_side = 'to'
            else:
                match_side = 'from'  # fallback
            results.append({
                'endpoint': ep,
                'endpoint_label': meta.get('label', ep),
                'from_frag': canon_from,
                'to_frag': canon_to,
                'from_svg': fragment_to_svg(from_f, 120, 90),
                'to_svg': fragment_to_svg(to_f, 120, 90),
                'match_side': match_side,
                'transform': row['transform'],
                'num_pairs': int(row['num_pairs']),
                'mean_delta': round(float(row['mean_delta']), 4),
                'std_delta': round(float(row.get('std_delta', 0) or 0), 4),
            })

    reverse = sort_dir == 'desc'
    if sort_by == 'abs_delta':
        results.sort(key=lambda x: abs(x['mean_delta']), reverse=reverse)
    elif sort_by == 'mean_delta':
        results.sort(key=lambda x: x['mean_delta'], reverse=reverse)
    else:
        results.sort(key=lambda x: x['num_pairs'], reverse=reverse)

    if is_smarts:
        query_svg = None
    elif has_attachment:
        query_svg = fragment_to_svg(query_display, 140, 110)
    else:
        query_svg = mol_to_svg(query_display, 140, 110)

    return jsonify({
        'query': query_display,
        'query_svg': query_svg,
        'is_smarts': is_smarts,
        'has_attachment': has_attachment,
        'num_variants': len(query_canons),
        'total': len(results),
        'transforms': results[:200],
    })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    load_transforms()
    logger.info("Starting MMP-ADME Explorer on http://localhost:5001")
    app.run(debug=False, port=5001, host='0.0.0.0')
