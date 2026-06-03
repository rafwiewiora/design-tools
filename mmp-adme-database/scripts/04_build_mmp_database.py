#!/usr/bin/env python
"""
Build Matched Molecular Pair (MMP) databases for ADME endpoints.

Uses:
1. mmpdb for fragmentation and indexing
2. Custom RDKit rdMMPA-based analysis for pair extraction
3. SQLite databases with detailed MMP statistics
"""

import os
import sys
import json
import logging
import subprocess
import tempfile
import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

from rdkit import Chem
from rdkit.Chem import AllChem, rdMMPA

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MMP_DIR = Path(__file__).parent.parent / "data" / "mmp_databases"
MMP_DIR.mkdir(parents=True, exist_ok=True)


def prepare_mmpdb_input(df, smiles_col='canonical_smiles', id_col='molecule_id'):
    """Prepare SMILES file for mmpdb fragmentation."""
    unique = df.drop_duplicates(subset=[smiles_col])
    logger.info(f"  {len(unique)} unique molecules for fragmentation")

    tmpfile = tempfile.NamedTemporaryFile(mode='w', suffix='.smi', delete=False)
    count = 0
    for _, row in unique.iterrows():
        smi = row[smiles_col]
        mol_id = str(row.get(id_col, f'mol_{count}'))
        if smi and len(str(smi)) > 0:
            tmpfile.write(f"{smi}\t{mol_id}\n")
            count += 1
    tmpfile.close()
    logger.info(f"  Wrote {count} molecules to {tmpfile.name}")
    return tmpfile.name


def run_mmpdb_pipeline(name, df, smiles_col='canonical_smiles', id_col='molecule_id',
                       value_col='value', property_name='value'):
    """Run the full mmpdb pipeline: fragment -> index -> loadprops."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Building mmpdb database for: {name}")
    logger.info(f"{'='*60}")

    db_path = MMP_DIR / f"{name}.mmpdb"
    smi_file = prepare_mmpdb_input(df, smiles_col, id_col)

    # Fragment
    frag_file = smi_file.replace('.smi', '.fragments')
    logger.info("  Step 1: Fragmenting molecules...")
    cmd = f"mmpdb fragment {smi_file} -o {frag_file}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=7200)
    if result.returncode != 0:
        logger.error(f"  Fragment error: {result.stderr}")
        return None
    logger.info(f"  Fragmentation complete")

    # Index
    logger.info("  Step 2: Indexing into MMP database...")
    cmd = f"mmpdb index {frag_file} -o {db_path}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=7200)
    if result.returncode != 0:
        logger.error(f"  Index error: {result.stderr}")
        return None
    logger.info(f"  Index complete: {db_path}")

    # Load properties
    # Build property file: ID\tproperty_name
    agg = df.groupby(id_col).agg({value_col: 'median'}).reset_index()
    prop_file = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
    prop_file.write(f"ID\t{property_name}\n")
    for _, row in agg.iterrows():
        if pd.notna(row[value_col]):
            prop_file.write(f"{row[id_col]}\t{row[value_col]}\n")
    prop_file.close()
    logger.info(f"  Wrote {len(agg)} property values")

    logger.info("  Step 3: Loading properties...")
    cmd = f"mmpdb loadprops -p {prop_file.name} {db_path}"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        logger.warning(f"  Loadprops warning: {result.stderr}")
    else:
        logger.info(f"  Properties loaded")

    # Cleanup
    for f in [smi_file, frag_file, prop_file.name]:
        try:
            os.unlink(f)
        except:
            pass

    return db_path


def extract_pairs_from_mmpdb(db_path, property_name='value'):
    """Extract matched molecular pairs from an mmpdb database."""
    logger.info(f"  Extracting pairs from mmpdb: {db_path}")

    pairs = []
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        # Check tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]
        logger.info(f"  Tables: {tables}")

        # mmpdb v3 schema: compound, rule_smiles, rule, environment_fingerprint,
        #   rule_environment, constant_smiles, pair, property_name, compound_property
        if 'pair' in tables and 'compound' in tables:
            # Determine schema version
            has_rule_smiles = 'rule_smiles' in tables
            has_env_fp = 'environment_fingerprint' in tables

            # Check if compound_property has data
            cursor.execute("SELECT COUNT(*) FROM compound_property")
            prop_count = cursor.fetchone()[0]
            logger.info(f"  Compound properties: {prop_count}")

            if has_rule_smiles:
                # mmpdb v3 schema: rule has from_smiles_id/to_smiles_id -> rule_smiles.id
                if prop_count > 0:
                    query = """
                        SELECT
                            c1.public_id, c1.clean_smiles,
                            c2.public_id, c2.clean_smiles,
                            rs_from.smiles, rs_to.smiles,
                            cs.smiles as context_smiles,
                            cp1.value, cp2.value
                        FROM pair p
                        JOIN rule_environment re ON p.rule_environment_id = re.id
                        JOIN rule r ON re.rule_id = r.id
                        JOIN rule_smiles rs_from ON r.from_smiles_id = rs_from.id
                        JOIN rule_smiles rs_to ON r.to_smiles_id = rs_to.id
                        JOIN constant_smiles cs ON p.constant_id = cs.id
                        JOIN compound c1 ON p.compound1_id = c1.id
                        JOIN compound c2 ON p.compound2_id = c2.id
                        LEFT JOIN compound_property cp1 ON cp1.compound_id = c1.id
                        LEFT JOIN compound_property cp2 ON cp2.compound_id = c2.id
                    """
                else:
                    query = """
                        SELECT
                            c1.public_id, c1.clean_smiles,
                            c2.public_id, c2.clean_smiles,
                            rs_from.smiles, rs_to.smiles,
                            cs.smiles as context_smiles,
                            NULL, NULL
                        FROM pair p
                        JOIN rule_environment re ON p.rule_environment_id = re.id
                        JOIN rule r ON re.rule_id = r.id
                        JOIN rule_smiles rs_from ON r.from_smiles_id = rs_from.id
                        JOIN rule_smiles rs_to ON r.to_smiles_id = rs_to.id
                        JOIN constant_smiles cs ON p.constant_id = cs.id
                        JOIN compound c1 ON p.compound1_id = c1.id
                        JOIN compound c2 ON p.compound2_id = c2.id
                    """
            else:
                # mmpdb v2 schema
                if prop_count > 0:
                    query = """
                        SELECT
                            c1.public_id, c1.clean_smiles,
                            c2.public_id, c2.clean_smiles,
                            r.from_smiles, r.to_smiles,
                            e.smiles as context_smiles,
                            cp1.value, cp2.value
                        FROM pair p
                        JOIN rule_environment re ON p.rule_environment_id = re.id
                        JOIN rule r ON re.rule_id = r.id
                        JOIN environment e ON re.environment_id = e.id
                        JOIN compound c1 ON p.compound1_id = c1.id
                        JOIN compound c2 ON p.compound2_id = c2.id
                        LEFT JOIN compound_property cp1 ON cp1.compound_id = c1.id
                        LEFT JOIN compound_property cp2 ON cp2.compound_id = c2.id
                    """
                else:
                    query = """
                        SELECT
                            c1.public_id, c1.clean_smiles,
                            c2.public_id, c2.clean_smiles,
                            r.from_smiles, r.to_smiles,
                            e.smiles as context_smiles,
                            NULL, NULL
                        FROM pair p
                        JOIN rule_environment re ON p.rule_environment_id = re.id
                        JOIN rule r ON re.rule_id = r.id
                        JOIN environment e ON re.environment_id = e.id
                        JOIN compound c1 ON p.compound1_id = c1.id
                        JOIN compound c2 ON p.compound2_id = c2.id
                    """

            cursor.execute(query)
            for row in cursor.fetchall():
                mol_id_1, smi_1, mol_id_2, smi_2, from_smi, to_smi, ctx, val_1, val_2 = row
                entry = {
                    'smiles_1': smi_1,
                    'smiles_2': smi_2,
                    'mol_id_1': mol_id_1,
                    'mol_id_2': mol_id_2,
                    'core': ctx,
                    'constant_part': ctx,
                    'variable_1': from_smi,
                    'variable_2': to_smi,
                    'transform': f"{from_smi}>>{to_smi}",
                }
                if val_1 is not None and val_2 is not None:
                    entry['value_1'] = val_1
                    entry['value_2'] = val_2
                    entry['delta'] = val_2 - val_1
                pairs.append(entry)

        conn.close()
    except Exception as e:
        logger.warning(f"  Error extracting from mmpdb: {e}")
        import traceback
        traceback.print_exc()

    logger.info(f"  Extracted {len(pairs)} pairs from mmpdb")
    return pairs


def build_custom_mmp_db(name, df, smiles_col='canonical_smiles', id_col='molecule_id',
                         value_col='value', property_name='value'):
    """
    Build a custom MMP database using RDKit rdMMPA fragmentation.
    For each molecule, generate single-cut fragments.
    Match molecules sharing a common core fragment.
    """
    logger.info(f"\n  Building custom MMP analysis for {name}...")

    # Deduplicate and aggregate
    agg = df.groupby(smiles_col).agg({
        value_col: 'median',
        id_col: 'first',
    }).reset_index()
    agg = agg[agg[value_col].notna()]

    logger.info(f"  {len(agg)} unique molecules with property values")

    # Fragment each molecule and build index:
    # key = constant_fragment (the larger part) -> list of (variable_fragment, smiles, value)
    frag_index = defaultdict(list)

    for idx, row in agg.iterrows():
        smi = row[smiles_col]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        try:
            frags = rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False)
            for core, chains in frags:
                if not chains:
                    continue
                # For single-cut: core is empty, chains = "frag1.frag2"
                parts = chains.split('.')
                if len(parts) != 2:
                    continue

                # Each part has an attachment point [*:1]
                # The "constant" part is the larger one (context)
                # The "variable" part is the smaller one (R-group)
                p1, p2 = parts[0], parts[1]

                # Determine which is constant (larger) and variable (smaller)
                # by counting heavy atoms
                m1 = Chem.MolFromSmiles(p1)
                m2 = Chem.MolFromSmiles(p2)
                if m1 is None or m2 is None:
                    continue

                ha1 = m1.GetNumHeavyAtoms()
                ha2 = m2.GetNumHeavyAtoms()

                if ha1 >= ha2:
                    constant, variable = p1, p2
                else:
                    constant, variable = p2, p1

                frag_index[constant].append({
                    'smiles': smi,
                    'variable': variable,
                    'value': row[value_col],
                    'mol_id': row[id_col],
                })
        except Exception:
            pass

    # Generate matched molecular pairs
    pairs = []
    for constant, mols in frag_index.items():
        if len(mols) < 2:
            continue

        # Group by variable fragment to avoid same-fragment pairs
        # Generate all pairs between molecules with different variable parts
        for i in range(len(mols)):
            for j in range(i+1, len(mols)):
                m1 = mols[i]
                m2 = mols[j]

                # Only pair if they have different variable parts
                if m1['variable'] == m2['variable']:
                    continue
                # Only pair if they're different molecules
                if m1['smiles'] == m2['smiles']:
                    continue

                delta = m2['value'] - m1['value']

                pairs.append({
                    'smiles_1': m1['smiles'],
                    'smiles_2': m2['smiles'],
                    'mol_id_1': m1['mol_id'],
                    'mol_id_2': m2['mol_id'],
                    'core': constant,
                    'constant_part': constant,
                    'variable_1': m1['variable'],
                    'variable_2': m2['variable'],
                    'value_1': m1['value'],
                    'value_2': m2['value'],
                    'delta': delta,
                    'transform': f"{m1['variable']}>>{m2['variable']}",
                })

    logger.info(f"  Generated {len(pairs)} matched molecular pairs")

    pairs_df = pd.DataFrame(pairs)

    if len(pairs_df) > 0:
        # Save pairs
        pairs_df.to_csv(MMP_DIR / f"{name}_pairs.csv", index=False)

        # Aggregate transformations
        transform_stats = pairs_df.groupby('transform').agg(
            num_pairs=('delta', 'count'),
            mean_delta=('delta', 'mean'),
            median_delta=('delta', 'median'),
            std_delta=('delta', 'std'),
            min_delta=('delta', 'min'),
            max_delta=('delta', 'max'),
        ).reset_index()

        transform_stats = transform_stats.sort_values('num_pairs', ascending=False)
        transform_stats.to_csv(MMP_DIR / f"{name}_transforms.csv", index=False)

        logger.info(f"  {len(transform_stats)} unique transformations")
        logger.info(f"  Top 10 most frequent transforms:")
        for _, row in transform_stats.head(10).iterrows():
            logger.info(f"    {row['transform']}: {row['num_pairs']} pairs, "
                       f"mean delta = {row['mean_delta']:.3f}")

    return pairs_df


def build_sqlite_database(name, pairs_df, transforms_df=None):
    """Build a comprehensive SQLite database for the MMP analysis."""
    db_path = MMP_DIR / f"{name}_analysis.db"
    logger.info(f"  Building SQLite database: {db_path}")

    conn = sqlite3.connect(str(db_path))

    # Insert pairs
    if len(pairs_df) > 0:
        pairs_df.to_sql('pairs', conn, if_exists='replace', index=False)

    # Insert transforms
    if transforms_df is not None and len(transforms_df) > 0:
        transforms_df['category'] = transforms_df['transform'].apply(categorize_transform)
        transforms_df.to_sql('transforms', conn, if_exists='replace', index=False)

    # Create indices
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pairs_transform ON pairs(transform)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pairs_smiles1 ON pairs(smiles_1)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pairs_smiles2 ON pairs(smiles_2)")
    if transforms_df is not None:
        conn.execute("CREATE INDEX IF NOT EXISTS idx_transforms_num ON transforms(num_pairs DESC)")

    conn.commit()
    conn.close()

    logger.info(f"  SQLite database saved: {db_path}")
    return db_path


def categorize_transform(transform):
    """Categorize a molecular transformation."""
    parts = transform.split('>>')
    if len(parts) != 2:
        return 'other'

    lhs, rhs = parts[0], parts[1]

    # Check for halogen changes
    halogens = {'F', 'Cl', 'Br', 'I'}
    lhs_has_hal = any(h in lhs for h in halogens)
    rhs_has_hal = any(h in rhs for h in halogens)

    if lhs_has_hal or rhs_has_hal:
        return 'halogen_modification'

    # Check for ring changes
    if ('c1' in lhs or 'C1' in lhs) or ('c1' in rhs or 'C1' in rhs):
        return 'ring_modification'

    # Check for heteroatom changes
    if ('N' in lhs or 'O' in lhs or 'S' in lhs) and ('N' in rhs or 'O' in rhs or 'S' in rhs):
        return 'heteroatom_swap'

    # Check for size changes
    lhs_mol = Chem.MolFromSmiles(lhs)
    rhs_mol = Chem.MolFromSmiles(rhs)
    if lhs_mol and rhs_mol:
        size_diff = rhs_mol.GetNumHeavyAtoms() - lhs_mol.GetNumHeavyAtoms()
        if size_diff > 0:
            return 'growth'
        elif size_diff < 0:
            return 'truncation'

    return 'substitution'


def main():
    logger.info("Building MMP databases")
    logger.info(f"Processed data dir: {PROCESSED_DIR}")
    logger.info(f"MMP database dir: {MMP_DIR}")

    processed_files = list(PROCESSED_DIR.glob("*.csv"))
    logger.info(f"Available processed files: {[f.name for f in processed_files]}")

    results = {}

    # =========================================================================
    # 1. CYP3A4 - try quantitative first, then binary
    # =========================================================================
    cyp_quant_file = PROCESSED_DIR / "cyp3a4_quantitative.csv"
    cyp_all_file = PROCESSED_DIR / "cyp3a4_all.csv"
    cyp_binary_file = PROCESSED_DIR / "cyp3a4_binary.csv"

    if cyp_quant_file.exists():
        logger.info("\n>>> CYP3A4 Quantitative MMP Database <<<")
        df = pd.read_csv(cyp_quant_file)

        if 'pvalue' in df.columns:
            df_valid = df[df['pvalue'].notna()].copy()
            if len(df_valid) > 50:
                db_path = run_mmpdb_pipeline(
                    'cyp3a4_pic50', df_valid,
                    value_col='pvalue', property_name='pIC50'
                )

                # Extract pairs from mmpdb
                if db_path and db_path.exists():
                    mmpdb_pairs = extract_pairs_from_mmpdb(db_path, 'pIC50')
                    if mmpdb_pairs:
                        pairs_df = pd.DataFrame(mmpdb_pairs)
                        pairs_df.to_csv(MMP_DIR / "cyp3a4_pic50_pairs.csv", index=False)

                # Also custom analysis
                pairs_df = build_custom_mmp_db(
                    'cyp3a4_pic50', df_valid,
                    value_col='pvalue', property_name='pIC50'
                )
                if len(pairs_df) > 0:
                    transform_stats = pd.read_csv(MMP_DIR / "cyp3a4_pic50_transforms.csv")
                    build_sqlite_database('cyp3a4_pic50', pairs_df, transform_stats)
                    results['cyp3a4_pic50'] = {
                        'molecules': len(df_valid),
                        'pairs': len(pairs_df),
                        'transforms': len(transform_stats),
                    }

    elif cyp_all_file.exists():
        logger.info("\n>>> CYP3A4 (all data) <<<")
        df = pd.read_csv(cyp_all_file)

        # Try quantitative IC50/Ki data
        ic50_data = df[df['value_type'].isin(['IC50', 'Ki']) & df['value'].notna() & (df['value'] > 0)].copy()
        if len(ic50_data) > 50:
            ic50_data['pvalue'] = -np.log10(ic50_data['value'] * 1e-9)

            db_path = run_mmpdb_pipeline(
                'cyp3a4_pic50', ic50_data,
                value_col='pvalue', property_name='pIC50'
            )

            if db_path and db_path.exists():
                mmpdb_pairs = extract_pairs_from_mmpdb(db_path, 'pIC50')
                if mmpdb_pairs:
                    mmpdb_pairs_df = pd.DataFrame(mmpdb_pairs)
                    mmpdb_pairs_df.to_csv(MMP_DIR / "cyp3a4_pic50_mmpdb_pairs.csv", index=False)

            pairs_df = build_custom_mmp_db(
                'cyp3a4_pic50', ic50_data,
                value_col='pvalue', property_name='pIC50'
            )
            if len(pairs_df) > 0:
                transform_stats = pd.read_csv(MMP_DIR / "cyp3a4_pic50_transforms.csv")
                build_sqlite_database('cyp3a4_pic50', pairs_df, transform_stats)
                results['cyp3a4_pic50'] = {
                    'molecules': len(ic50_data),
                    'pairs': len(pairs_df),
                    'transforms': len(transform_stats),
                }
        else:
            logger.info(f"  Only {len(ic50_data)} quantitative CYP3A4 records, skipping")

    # CYP3A4 binary data for MMP
    if cyp_binary_file.exists():
        logger.info("\n>>> CYP3A4 Binary Inhibition MMP Database <<<")
        df = pd.read_csv(cyp_binary_file)
        if 'inhibitor' in df.columns:
            val_col = 'inhibitor'
        elif 'value' in df.columns:
            val_col = 'value'
        else:
            val_col = None

        if val_col and len(df) > 50:
            db_path = run_mmpdb_pipeline(
                'cyp3a4_binary', df,
                value_col=val_col, property_name='inhibitor'
            )

            if db_path and db_path.exists():
                mmpdb_pairs = extract_pairs_from_mmpdb(db_path, 'inhibitor')
                if mmpdb_pairs:
                    mmpdb_df = pd.DataFrame(mmpdb_pairs)
                    mmpdb_df.to_csv(MMP_DIR / "cyp3a4_binary_mmpdb_pairs.csv", index=False)
                    logger.info(f"  mmpdb pairs: {len(mmpdb_df)}")

            pairs_df = build_custom_mmp_db(
                'cyp3a4_binary', df,
                value_col=val_col, property_name='inhibitor'
            )
            if len(pairs_df) > 0:
                transform_stats = pd.read_csv(MMP_DIR / "cyp3a4_binary_transforms.csv")
                build_sqlite_database('cyp3a4_binary', pairs_df, transform_stats)
                results['cyp3a4_binary'] = {
                    'molecules': len(df),
                    'pairs': len(pairs_df),
                    'transforms': len(transform_stats),
                }

    # =========================================================================
    # 2. Microsomal stability
    # =========================================================================
    micro_file = PROCESSED_DIR / "microsomal_human.csv"
    if not micro_file.exists():
        micro_file = PROCESSED_DIR / "microsomal_all.csv"

    if micro_file.exists():
        logger.info("\n>>> Microsomal Stability MMP Database <<<")
        df = pd.read_csv(micro_file)

        # CLint data (continuous)
        clint = df[df['value_type'] == 'CLint'].copy()
        if len(clint) > 50:
            clint_valid = clint[clint['value'].notna() & (clint['value'] > 0)].copy()
            clint_valid['log_clint'] = np.log10(clint_valid['value'])

            db_path = run_mmpdb_pipeline(
                'microsomal_clint', clint_valid,
                value_col='log_clint', property_name='log_CLint'
            )

            if db_path and db_path.exists():
                mmpdb_pairs = extract_pairs_from_mmpdb(db_path, 'log_CLint')
                if mmpdb_pairs:
                    pd.DataFrame(mmpdb_pairs).to_csv(MMP_DIR / "microsomal_clint_mmpdb_pairs.csv", index=False)
                    logger.info(f"  mmpdb pairs: {len(mmpdb_pairs)}")

            pairs_df = build_custom_mmp_db(
                'microsomal_clint', clint_valid,
                value_col='log_clint', property_name='log_CLint'
            )

            if len(pairs_df) > 0:
                transform_stats = pd.read_csv(MMP_DIR / "microsomal_clint_transforms.csv")
                build_sqlite_database('microsomal_clint', pairs_df, transform_stats)
                results['microsomal_clint'] = {
                    'molecules': len(clint_valid),
                    'pairs': len(pairs_df),
                    'transforms': len(transform_stats),
                }

        # t1/2 data
        t12 = df[df['value_type'] == 't1/2'].copy()
        if len(t12) > 50:
            t12_valid = t12[t12['value'].notna() & (t12['value'] > 0)].copy()
            t12_valid['log_t12'] = np.log10(t12_valid['value'])

            pairs_df = build_custom_mmp_db(
                'microsomal_t12', t12_valid,
                value_col='log_t12', property_name='log_t1/2'
            )
            if len(pairs_df) > 0:
                transform_stats = pd.read_csv(MMP_DIR / "microsomal_t12_transforms.csv")
                build_sqlite_database('microsomal_t12', pairs_df, transform_stats)
                results['microsomal_t12'] = {
                    'molecules': len(t12_valid),
                    'pairs': len(pairs_df),
                    'transforms': len(transform_stats),
                }

        # HLM/RLM binary stability data
        stab_binary = df[df['value_type'] == 'stability_binary'].copy()
        if len(stab_binary) > 50:
            # Split by species
            for species in stab_binary['species'].unique():
                sp_data = stab_binary[stab_binary['species'] == species].copy()
                if len(sp_data) > 50:
                    sp_name = f"microsomal_{species}_binary"
                    db_path = run_mmpdb_pipeline(
                        sp_name, sp_data,
                        value_col='value', property_name='stable'
                    )
                    if db_path and db_path.exists():
                        mmpdb_pairs = extract_pairs_from_mmpdb(db_path, 'stable')
                        if mmpdb_pairs:
                            pd.DataFrame(mmpdb_pairs).to_csv(MMP_DIR / f"{sp_name}_mmpdb_pairs.csv", index=False)

                    pairs_df = build_custom_mmp_db(
                        sp_name, sp_data,
                        value_col='value', property_name='stable'
                    )
                    if len(pairs_df) > 0:
                        transform_stats = pd.read_csv(MMP_DIR / f"{sp_name}_transforms.csv")
                        build_sqlite_database(sp_name, pairs_df, transform_stats)
                        results[sp_name] = {
                            'molecules': len(sp_data),
                            'pairs': len(pairs_df),
                            'transforms': len(transform_stats),
                        }

    # =========================================================================
    # 3. Hepatocyte stability
    # =========================================================================
    hepato_file = PROCESSED_DIR / "hepatocyte_human.csv"
    if not hepato_file.exists():
        hepato_file = PROCESSED_DIR / "hepatocyte_all.csv"

    if hepato_file.exists():
        logger.info("\n>>> Hepatocyte Stability MMP Database <<<")
        df = pd.read_csv(hepato_file)

        clint = df[df['value_type'] == 'CLint'].copy()
        if len(clint) > 50:
            clint_valid = clint[clint['value'].notna() & (clint['value'] > 0)].copy()
            clint_valid['log_clint'] = np.log10(clint_valid['value'])

            db_path = run_mmpdb_pipeline(
                'hepatocyte_clint', clint_valid,
                value_col='log_clint', property_name='log_CLint'
            )

            if db_path and db_path.exists():
                mmpdb_pairs = extract_pairs_from_mmpdb(db_path, 'log_CLint')
                if mmpdb_pairs:
                    pd.DataFrame(mmpdb_pairs).to_csv(MMP_DIR / "hepatocyte_clint_mmpdb_pairs.csv", index=False)
                    logger.info(f"  mmpdb pairs: {len(mmpdb_pairs)}")

            pairs_df = build_custom_mmp_db(
                'hepatocyte_clint', clint_valid,
                value_col='log_clint', property_name='log_CLint'
            )

            if len(pairs_df) > 0:
                transform_stats = pd.read_csv(MMP_DIR / "hepatocyte_clint_transforms.csv")
                build_sqlite_database('hepatocyte_clint', pairs_df, transform_stats)
                results['hepatocyte_clint'] = {
                    'molecules': len(clint_valid),
                    'pairs': len(pairs_df),
                    'transforms': len(transform_stats),
                }

        t12 = df[df['value_type'] == 't1/2'].copy()
        if len(t12) > 50:
            t12_valid = t12[t12['value'].notna() & (t12['value'] > 0)].copy()
            t12_valid['log_t12'] = np.log10(t12_valid['value'])

            pairs_df = build_custom_mmp_db(
                'hepatocyte_t12', t12_valid,
                value_col='log_t12', property_name='log_t1/2'
            )
            if len(pairs_df) > 0:
                transform_stats = pd.read_csv(MMP_DIR / "hepatocyte_t12_transforms.csv")
                build_sqlite_database('hepatocyte_t12', pairs_df, transform_stats)
                results['hepatocyte_t12'] = {
                    'molecules': len(t12_valid),
                    'pairs': len(pairs_df),
                    'transforms': len(transform_stats),
                }

    # =========================================================================
    # 4. CYP Panel (CYP1A2, CYP2C9, CYP2C19, CYP2D6)
    # =========================================================================
    cyp_isoforms = {
        'cyp1a2': 'CYP1A2',
        'cyp2c9': 'CYP2C9',
        'cyp2c19': 'CYP2C19',
        'cyp2d6': 'CYP2D6',
    }

    for cyp_key, cyp_label in cyp_isoforms.items():
        panel_file = PROCESSED_DIR / f"cyp_{cyp_key}_all.csv"
        if not panel_file.exists():
            continue

        logger.info(f"\n>>> {cyp_label} Inhibition MMP Database <<<")
        df = pd.read_csv(panel_file)

        # Binary inhibition data
        binary_data = df[df['value_type'] == 'binary_inhibition'].copy()
        if len(binary_data) > 100:
            binary_agg = binary_data.groupby('canonical_smiles').agg(
                value=('value', 'median'),
                molecule_id=('molecule_id', 'first')
            ).reset_index()
            binary_agg['inhibitor'] = (binary_agg['value'] >= 0.5).astype(int)

            endpoint_name = f'{cyp_key}_binary'
            db_path = run_mmpdb_pipeline(
                endpoint_name, binary_agg,
                value_col='inhibitor', property_name='inhibitor'
            )
            if db_path and db_path.exists():
                mmpdb_pairs = extract_pairs_from_mmpdb(db_path, 'inhibitor')
                if mmpdb_pairs:
                    pd.DataFrame(mmpdb_pairs).to_csv(
                        MMP_DIR / f"{endpoint_name}_mmpdb_pairs.csv", index=False)

            pairs_df = build_custom_mmp_db(
                endpoint_name, binary_agg,
                value_col='inhibitor', property_name='inhibitor'
            )
            if len(pairs_df) > 0:
                transform_stats = pd.read_csv(MMP_DIR / f"{endpoint_name}_transforms.csv")
                build_sqlite_database(endpoint_name, pairs_df, transform_stats)
                results[endpoint_name] = {
                    'molecules': len(binary_agg),
                    'pairs': len(pairs_df),
                    'transforms': len(transform_stats),
                }

        # Quantitative data (IC50/Ki) for isoforms that have it
        quant_data = df[df['value_type'].isin(['IC50', 'Ki'])].copy()
        if len(quant_data) > 100:
            quant_data = quant_data[quant_data['value'].notna() & (quant_data['value'] > 0)]
            quant_data['pvalue'] = -np.log10(quant_data['value'] * 1e-9)  # nM to M then pIC50
            quant_agg = quant_data.groupby('canonical_smiles').agg(
                pvalue=('pvalue', 'median'),
                molecule_id=('molecule_id', 'first')
            ).reset_index()

            endpoint_name = f'{cyp_key}_pic50'
            pairs_df = build_custom_mmp_db(
                endpoint_name, quant_agg,
                value_col='pvalue', property_name='pIC50'
            )
            if len(pairs_df) > 0:
                transform_stats = pd.read_csv(MMP_DIR / f"{endpoint_name}_transforms.csv")
                build_sqlite_database(endpoint_name, pairs_df, transform_stats)
                results[endpoint_name] = {
                    'molecules': len(quant_agg),
                    'pairs': len(pairs_df),
                    'transforms': len(transform_stats),
                }

    # Save results
    with open(MMP_DIR / "mmp_build_summary.json", 'w') as f:
        json.dump(results, f, indent=2)

    logger.info("\n" + "="*60)
    logger.info("MMP DATABASE BUILD SUMMARY")
    logger.info("="*60)
    for endpoint, stats in results.items():
        logger.info(f"{endpoint}:")
        logger.info(f"  Molecules:  {stats['molecules']:>8,}")
        logger.info(f"  Pairs:      {stats['pairs']:>8,}")
        logger.info(f"  Transforms: {stats['transforms']:>8,}")
    logger.info("="*60)


if __name__ == '__main__':
    main()
