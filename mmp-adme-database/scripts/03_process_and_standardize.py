#!/usr/bin/env python
"""
Process and standardize all downloaded ADME data into clean, unified formats.
Produces three cleaned datasets:
  1. cyp3a4_clean.csv - CYP3A4 inhibition (IC50 in nM, pIC50)
  2. microsomal_clean.csv - Microsomal stability (CLint in uL/min/mg, t1/2 in min)
  3. hepatocyte_clean.csv - Hepatocyte stability (CLint in uL/min/million cells, t1/2 in min)

Each dataset has: smiles, canonical_smiles, molecule_id, value, unit, source
"""

import os
import sys
import json
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors, MolStandardize

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def standardize_smiles(smiles):
    """Standardize SMILES using RDKit."""
    if pd.isna(smiles) or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        # Remove salts/fragments - keep largest fragment
        mol = MolStandardize.rdMolStandardize.FragmentParent(mol)
        # Standardize
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except:
        return None


def compute_descriptors(smiles):
    """Compute basic descriptors for filtering."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}
        return {
            'mw': Descriptors.MolWt(mol),
            'logp': Descriptors.MolLogP(mol),
            'hba': Descriptors.NumHAcceptors(mol),
            'hbd': Descriptors.NumHDonors(mol),
            'tpsa': Descriptors.TPSA(mol),
            'rotatable_bonds': Descriptors.NumRotatableBonds(mol),
            'heavy_atoms': mol.GetNumHeavyAtoms(),
            'rings': Descriptors.RingCount(mol),
        }
    except:
        return {}


def process_cyp3a4():
    """Process and clean CYP3A4 inhibition data."""
    logger.info("=== Processing CYP3A4 data ===")

    all_data = []

    # 1. ChEMBL CYP3A4 data
    chembl_file = RAW_DIR / "chembl_cyp3a4_inhibition.csv"
    if chembl_file.exists():
        df = pd.read_csv(chembl_file)
        logger.info(f"  ChEMBL CYP3A4: {len(df)} records")

        # Filter for IC50 values in nM
        ic50 = df[df['standard_type'] == 'IC50'].copy()
        ic50 = ic50[ic50['standard_units'] == 'nM']
        ic50 = ic50[ic50['standard_value'].notna()]
        ic50 = ic50[ic50['canonical_smiles'].notna()]

        # Keep only = relations (not > or <)
        if 'standard_relation' in ic50.columns:
            ic50 = ic50[ic50['standard_relation'].isin(["'='", '=', np.nan, None, ''])]

        for _, row in ic50.iterrows():
            all_data.append({
                'smiles': row['canonical_smiles'],
                'molecule_id': row.get('molecule_chembl_id', ''),
                'value': float(row['standard_value']),
                'value_type': 'IC50',
                'unit': 'nM',
                'pvalue': float(row['pchembl_value']) if pd.notna(row.get('pchembl_value')) else None,
                'assay_id': row.get('assay_chembl_id', ''),
                'assay_desc': row.get('assay_description', ''),
                'source': 'ChEMBL',
            })

        # Also get Ki data
        ki = df[df['standard_type'] == 'Ki'].copy()
        ki = ki[ki['standard_units'] == 'nM']
        ki = ki[ki['standard_value'].notna()]
        ki = ki[ki['canonical_smiles'].notna()]

        for _, row in ki.iterrows():
            all_data.append({
                'smiles': row['canonical_smiles'],
                'molecule_id': row.get('molecule_chembl_id', ''),
                'value': float(row['standard_value']),
                'value_type': 'Ki',
                'unit': 'nM',
                'pvalue': float(row['pchembl_value']) if pd.notna(row.get('pchembl_value')) else None,
                'assay_id': row.get('assay_chembl_id', ''),
                'assay_desc': row.get('assay_description', ''),
                'source': 'ChEMBL',
            })

        logger.info(f"  Extracted {len(all_data)} IC50/Ki records from ChEMBL")

    # 2. TDC CYP3A4 Veith data (binary classification)
    # Try both naming conventions
    for tdc_filename in ["tdc_cyp3a4_veith_proper.csv", "tdc_cyp3a4_veith.csv"]:
        tdc_file = RAW_DIR / tdc_filename
        if tdc_file.exists():
            try:
                df = pd.read_csv(tdc_file)
                logger.info(f"  TDC CYP3A4 Veith ({tdc_filename}): {len(df)} records")

                # TDC format: Drug_ID, Drug, Y (0/1)
                smiles_col = None
                label_col = None
                for col in df.columns:
                    cl = col.lower()
                    if cl in ['drug', 'smiles', 'drug_smiles']:
                        smiles_col = col
                    if cl in ['y', 'label', 'activity']:
                        label_col = col

                if smiles_col and label_col:
                    for _, row in df.iterrows():
                        if pd.notna(row[smiles_col]):
                            all_data.append({
                                'smiles': row[smiles_col],
                                'molecule_id': str(row.get('Drug_ID', row.get('drug_id', ''))),
                                'value': float(row[label_col]),
                                'value_type': 'binary_inhibition',
                                'unit': '0/1',
                                'pvalue': None,
                                'assay_id': 'TDC_Veith_CYP3A4',
                                'assay_desc': 'Veith et al. CYP3A4 inhibition (Tox21)',
                                'source': 'TDC',
                            })
                    logger.info(f"  Added {len(df)} TDC CYP3A4 binary data records")
                break  # Use first found file
            except Exception as e:
                logger.warning(f"  Error reading TDC CYP3A4: {e}")

    # 3. BindingDB CYP3A4 data
    bindingdb_file = RAW_DIR / "bindingdb_cyp3a4.csv"
    if bindingdb_file.exists():
        try:
            df = pd.read_csv(bindingdb_file, low_memory=False)
            logger.info(f"  BindingDB CYP3A4: {len(df)} records")

            for _, row in df.iterrows():
                smiles = row.get('Ligand SMILES')
                if pd.isna(smiles):
                    continue

                # Try IC50 first, then Ki
                ic50_val = row.get('IC50 (nM)')
                ki_val = row.get('Ki (nM)')

                if pd.notna(ic50_val):
                    try:
                        val = float(ic50_val)
                        all_data.append({
                            'smiles': smiles,
                            'molecule_id': str(row.get('BindingDB MonomerID', '')),
                            'value': val,
                            'value_type': 'IC50',
                            'unit': 'nM',
                            'pvalue': -np.log10(val * 1e-9) if val > 0 else None,
                            'assay_id': 'BindingDB',
                            'assay_desc': 'BindingDB CYP3A4',
                            'source': 'BindingDB',
                        })
                    except (ValueError, TypeError):
                        pass

                if pd.notna(ki_val):
                    try:
                        val = float(ki_val)
                        all_data.append({
                            'smiles': smiles,
                            'molecule_id': str(row.get('BindingDB MonomerID', '')),
                            'value': val,
                            'value_type': 'Ki',
                            'unit': 'nM',
                            'pvalue': -np.log10(val * 1e-9) if val > 0 else None,
                            'assay_id': 'BindingDB',
                            'assay_desc': 'BindingDB CYP3A4',
                            'source': 'BindingDB',
                        })
                    except (ValueError, TypeError):
                        pass

            logger.info(f"  Total records after adding BindingDB: {len(all_data)}")
        except Exception as e:
            logger.warning(f"  Error reading BindingDB CYP3A4: {e}")

    # 4. PubChem CYP3A4 data
    pubchem_file = RAW_DIR / "pubchem_cyp3a4.csv"
    if pubchem_file.exists():
        try:
            df = pd.read_csv(pubchem_file, low_memory=False)
            logger.info(f"  PubChem CYP3A4: {len(df)} records")
            # PubChem format varies by assay - extract what we can
            smiles_col = next((c for c in df.columns if 'smiles' in c.lower()), None)
            activity_col = next((c for c in df.columns if 'activity' in c.lower() or 'outcome' in c.lower()), None)

            if smiles_col:
                for _, row in df.iterrows():
                    if pd.notna(row.get(smiles_col)):
                        val = row.get(activity_col, row.get('PUBCHEM_ACTIVITY_SCORE', None))
                        all_data.append({
                            'smiles': row[smiles_col],
                            'molecule_id': str(row.get('PUBCHEM_CID', row.get('PUBCHEM_SID', ''))),
                            'value': float(val) if pd.notna(val) else None,
                            'value_type': 'activity_score',
                            'unit': 'score',
                            'pvalue': None,
                            'assay_id': str(row.get('assay_aid', '')),
                            'assay_desc': str(row.get('assay_name', '')),
                            'source': 'PubChem',
                        })
        except Exception as e:
            logger.warning(f"  Error reading PubChem CYP3A4: {e}")

    # Build final dataframe
    result_df = pd.DataFrame(all_data)

    if len(result_df) > 0:
        # Standardize SMILES
        logger.info(f"  Standardizing {len(result_df)} SMILES...")
        result_df['canonical_smiles'] = result_df['smiles'].apply(standardize_smiles)
        result_df = result_df[result_df['canonical_smiles'].notna()]
        logger.info(f"  {len(result_df)} records with valid SMILES")

        # Remove very small / very large molecules
        logger.info("  Computing descriptors for filtering...")
        descs = result_df['canonical_smiles'].apply(compute_descriptors).apply(pd.Series)
        result_df = pd.concat([result_df, descs], axis=1)

        # Filter: MW 100-900, heavy atoms > 5
        mask = (result_df['mw'] >= 100) & (result_df['mw'] <= 900) & (result_df['heavy_atoms'] > 5)
        result_df = result_df[mask]
        logger.info(f"  {len(result_df)} records after MW/size filter")

        # For IC50/Ki values, aggregate per molecule (median of values from same source)
        # Keep the quantitative data separate from binary
        quant = result_df[result_df['value_type'].isin(['IC50', 'Ki'])].copy()
        binary = result_df[result_df['value_type'] == 'binary_inhibition'].copy()

        if len(quant) > 0:
            # Aggregate: median IC50 per canonical_smiles
            quant_agg = quant.groupby('canonical_smiles').agg({
                'value': 'median',
                'pvalue': 'median',
                'molecule_id': 'first',
                'value_type': 'first',
                'unit': 'first',
                'source': lambda x: ';'.join(sorted(set(x))),
                'mw': 'first',
                'logp': 'first',
                'hba': 'first',
                'hbd': 'first',
                'tpsa': 'first',
                'heavy_atoms': 'first',
            }).reset_index()

            # Compute pIC50 where missing
            mask = quant_agg['pvalue'].isna() & quant_agg['value'].notna() & (quant_agg['value'] > 0)
            quant_agg.loc[mask, 'pvalue'] = -np.log10(quant_agg.loc[mask, 'value'] * 1e-9)

            quant_agg.to_csv(PROCESSED_DIR / "cyp3a4_quantitative.csv", index=False)
            logger.info(f"  Saved {len(quant_agg)} unique molecules with quantitative CYP3A4 data")

        if len(binary) > 0:
            binary_agg = binary.groupby('canonical_smiles').agg({
                'value': 'median',
                'molecule_id': 'first',
                'source': lambda x: ';'.join(sorted(set(x))),
                'mw': 'first',
                'logp': 'first',
            }).reset_index()
            binary_agg['inhibitor'] = (binary_agg['value'] >= 0.5).astype(int)

            binary_agg.to_csv(PROCESSED_DIR / "cyp3a4_binary.csv", index=False)
            logger.info(f"  Saved {len(binary_agg)} unique molecules with binary CYP3A4 data")

        # Save combined
        result_df.to_csv(PROCESSED_DIR / "cyp3a4_all.csv", index=False)
        logger.info(f"  Saved combined CYP3A4 dataset: {len(result_df)} records, {result_df['canonical_smiles'].nunique()} unique molecules")

    return result_df


def process_microsomal():
    """Process and clean microsomal stability data."""
    logger.info("=== Processing microsomal stability data ===")

    all_data = []

    # 1. ChEMBL microsomal data
    chembl_file = RAW_DIR / "chembl_microsomal_stability.csv"
    if chembl_file.exists():
        df = pd.read_csv(chembl_file, low_memory=False)
        logger.info(f"  ChEMBL microsomal: {len(df)} records")

        # Filter for relevant activity types
        relevant_types = ['CLint', 'Clint', 'T1/2', 't1/2', 'Stability',
                         'Metabolic stability', 'Intrinsic clearance',
                         'CL', 'Clearance', 'Half-life']

        for _, row in df.iterrows():
            std_type = str(row.get('standard_type', ''))
            std_val = row.get('standard_value')
            std_units = str(row.get('standard_units', ''))
            smiles = row.get('canonical_smiles')

            if pd.isna(smiles) or pd.isna(std_val):
                continue

            # Normalize activity type
            if std_type.lower() in ['clint', 'intrinsic clearance', 'cl']:
                value_type = 'CLint'
            elif std_type.lower() in ['t1/2', 'half-life']:
                value_type = 't1/2'
            elif std_type.lower() in ['stability', 'metabolic stability']:
                value_type = 'stability_pct'
            else:
                value_type = std_type

            # Determine species from assay description
            assay_desc = str(row.get('assay_description', '')).lower()
            species = 'unknown'
            if 'human' in assay_desc or 'hlm' in assay_desc:
                species = 'human'
            elif 'rat' in assay_desc or 'rlm' in assay_desc:
                species = 'rat'
            elif 'mouse' in assay_desc or 'mlm' in assay_desc:
                species = 'mouse'
            elif 'dog' in assay_desc:
                species = 'dog'

            all_data.append({
                'smiles': smiles,
                'molecule_id': row.get('molecule_chembl_id', ''),
                'value': float(std_val),
                'value_type': value_type,
                'unit': std_units,
                'species': species,
                'assay_id': row.get('assay_chembl_id', ''),
                'assay_desc': row.get('assay_description', ''),
                'source': 'ChEMBL',
            })

    # 2. TDC microsome clearance (AstraZeneca)
    for tdc_filename in ["tdc_clearance_microsome_az_proper.csv", "tdc_clearance_microsome_az.csv"]:
        tdc_file = RAW_DIR / tdc_filename
        if tdc_file.exists():
            try:
                df = pd.read_csv(tdc_file)
                logger.info(f"  TDC microsome clearance AZ ({tdc_filename}): {len(df)} records")

                smiles_col = next((c for c in df.columns if c.lower() in ['drug', 'smiles']), None)
                val_col = next((c for c in df.columns if c.lower() in ['y', 'label', 'value']), None)

                if smiles_col and val_col:
                    for _, row in df.iterrows():
                        if pd.notna(row[smiles_col]) and pd.notna(row[val_col]):
                            all_data.append({
                                'smiles': row[smiles_col],
                                'molecule_id': str(row.get('Drug_ID', row.get('drug_id', ''))),
                                'value': float(row[val_col]),
                                'value_type': 'CLint',
                                'unit': 'uL/min/mg',
                                'species': 'human',
                                'assay_id': 'TDC_microsome_AZ',
                                'assay_desc': 'AstraZeneca microsomal clearance',
                                'source': 'TDC',
                            })
                    logger.info(f"  Added {len(df)} TDC microsomal CLint records")
                break
            except Exception as e:
                logger.warning(f"  Error reading TDC microsome: {e}")

    # 3. TDC half-life Obach
    for tdc_filename in ["tdc_half_life_obach_proper.csv", "tdc_half_life_obach.csv"]:
        tdc_file = RAW_DIR / tdc_filename
        if tdc_file.exists():
            try:
                df = pd.read_csv(tdc_file)
                logger.info(f"  TDC half-life Obach ({tdc_filename}): {len(df)} records")

                smiles_col = next((c for c in df.columns if c.lower() in ['drug', 'smiles']), None)
                val_col = next((c for c in df.columns if c.lower() in ['y', 'label', 'value']), None)

                if smiles_col and val_col:
                    for _, row in df.iterrows():
                        if pd.notna(row[smiles_col]) and pd.notna(row[val_col]):
                            all_data.append({
                                'smiles': row[smiles_col],
                                'molecule_id': str(row.get('Drug_ID', row.get('drug_id', ''))),
                                'value': float(row[val_col]),
                                'value_type': 't1/2',
                                'unit': 'hr',
                                'species': 'human',
                                'assay_id': 'TDC_halflife_Obach',
                                'assay_desc': 'Obach et al. half-life',
                                'source': 'TDC',
                            })
                    logger.info(f"  Added {len(df)} TDC half-life records")
                break
            except Exception as e:
                logger.warning(f"  Error reading TDC half-life: {e}")

    # 4. TDC HLM (Human Liver Microsomes - binary stability)
    tdc_file = RAW_DIR / "tdc_hlm.csv"
    if tdc_file.exists():
        try:
            df = pd.read_csv(tdc_file)
            logger.info(f"  TDC HLM: {len(df)} records")
            smiles_col = next((c for c in df.columns if c.lower() in ['drug', 'smiles']), None)
            val_col = next((c for c in df.columns if c.lower() in ['y', 'label']), None)
            if smiles_col and val_col:
                for _, row in df.iterrows():
                    if pd.notna(row[smiles_col]):
                        all_data.append({
                            'smiles': row[smiles_col],
                            'molecule_id': str(row.get('Drug_ID', '')),
                            'value': float(row[val_col]),
                            'value_type': 'stability_binary',
                            'unit': '0/1',
                            'species': 'human',
                            'assay_id': 'TDC_HLM',
                            'assay_desc': 'Human liver microsome stability (binary)',
                            'source': 'TDC',
                        })
                logger.info(f"  Added {len(df)} TDC HLM binary records")
        except Exception as e:
            logger.warning(f"  Error reading TDC HLM: {e}")

    # 5. TDC RLM (Rat Liver Microsomes - binary stability)
    tdc_file = RAW_DIR / "tdc_rlm.csv"
    if tdc_file.exists():
        try:
            df = pd.read_csv(tdc_file)
            logger.info(f"  TDC RLM: {len(df)} records")
            smiles_col = next((c for c in df.columns if c.lower() in ['drug', 'smiles']), None)
            val_col = next((c for c in df.columns if c.lower() in ['y', 'label']), None)
            if smiles_col and val_col:
                for _, row in df.iterrows():
                    if pd.notna(row[smiles_col]):
                        all_data.append({
                            'smiles': row[smiles_col],
                            'molecule_id': str(row.get('Drug_ID', '')),
                            'value': float(row[val_col]),
                            'value_type': 'stability_binary',
                            'unit': '0/1',
                            'species': 'rat',
                            'assay_id': 'TDC_RLM',
                            'assay_desc': 'Rat liver microsome stability (binary)',
                            'source': 'TDC',
                        })
                logger.info(f"  Added {len(df)} TDC RLM binary records")
        except Exception as e:
            logger.warning(f"  Error reading TDC RLM: {e}")

    # Build final
    result_df = pd.DataFrame(all_data)

    if len(result_df) > 0:
        logger.info(f"  Standardizing {len(result_df)} SMILES...")
        result_df['canonical_smiles'] = result_df['smiles'].apply(standardize_smiles)
        result_df = result_df[result_df['canonical_smiles'].notna()]

        # Compute descriptors
        descs = result_df['canonical_smiles'].apply(compute_descriptors).apply(pd.Series)
        result_df = pd.concat([result_df, descs], axis=1)

        # Filter MW
        mask = (result_df['mw'] >= 100) & (result_df['mw'] <= 900) & (result_df['heavy_atoms'] > 5)
        result_df = result_df[mask]

        result_df.to_csv(PROCESSED_DIR / "microsomal_all.csv", index=False)
        logger.info(f"  Saved microsomal dataset: {len(result_df)} records, {result_df['canonical_smiles'].nunique()} unique molecules")

        # Also save human-only subset
        human = result_df[result_df['species'] == 'human']
        if len(human) > 0:
            human.to_csv(PROCESSED_DIR / "microsomal_human.csv", index=False)
            logger.info(f"  Human microsomal data: {len(human)} records, {human['canonical_smiles'].nunique()} unique molecules")

    return result_df


def process_hepatocyte():
    """Process and clean hepatocyte stability data."""
    logger.info("=== Processing hepatocyte stability data ===")

    all_data = []

    # 1. ChEMBL hepatocyte data
    chembl_file = RAW_DIR / "chembl_hepatocyte_stability.csv"
    if chembl_file.exists():
        df = pd.read_csv(chembl_file, low_memory=False)
        logger.info(f"  ChEMBL hepatocyte: {len(df)} records")

        for _, row in df.iterrows():
            std_type = str(row.get('standard_type', ''))
            std_val = row.get('standard_value')
            std_units = str(row.get('standard_units', ''))
            smiles = row.get('canonical_smiles')

            if pd.isna(smiles) or pd.isna(std_val):
                continue

            if std_type.lower() in ['clint', 'intrinsic clearance', 'cl']:
                value_type = 'CLint'
            elif std_type.lower() in ['t1/2', 'half-life']:
                value_type = 't1/2'
            elif std_type.lower() in ['stability', 'metabolic stability']:
                value_type = 'stability_pct'
            else:
                value_type = std_type

            assay_desc = str(row.get('assay_description', '')).lower()
            species = 'unknown'
            if 'human' in assay_desc:
                species = 'human'
            elif 'rat' in assay_desc:
                species = 'rat'
            elif 'mouse' in assay_desc:
                species = 'mouse'
            elif 'dog' in assay_desc:
                species = 'dog'

            all_data.append({
                'smiles': smiles,
                'molecule_id': row.get('molecule_chembl_id', ''),
                'value': float(std_val),
                'value_type': value_type,
                'unit': std_units,
                'species': species,
                'assay_id': row.get('assay_chembl_id', ''),
                'assay_desc': row.get('assay_description', ''),
                'source': 'ChEMBL',
            })

    # 2. TDC hepatocyte clearance AZ
    for tdc_filename in ["tdc_clearance_hepatocyte_az_proper.csv", "tdc_clearance_hepatocyte_az.csv"]:
        tdc_file = RAW_DIR / tdc_filename
        if tdc_file.exists():
            try:
                df = pd.read_csv(tdc_file)
                logger.info(f"  TDC hepatocyte clearance AZ ({tdc_filename}): {len(df)} records")

                smiles_col = next((c for c in df.columns if c.lower() in ['drug', 'smiles']), None)
                val_col = next((c for c in df.columns if c.lower() in ['y', 'label', 'value']), None)

                if smiles_col and val_col:
                    for _, row in df.iterrows():
                        if pd.notna(row[smiles_col]) and pd.notna(row[val_col]):
                            all_data.append({
                                'smiles': row[smiles_col],
                                'molecule_id': str(row.get('Drug_ID', row.get('drug_id', ''))),
                                'value': float(row[val_col]),
                                'value_type': 'CLint',
                                'unit': 'uL/min/million_cells',
                                'species': 'human',
                                'assay_id': 'TDC_hepatocyte_AZ',
                                'assay_desc': 'AstraZeneca hepatocyte clearance',
                                'source': 'TDC',
                            })
                    logger.info(f"  Added {len(df)} TDC hepatocyte CLint records")
                break
            except Exception as e:
                logger.warning(f"  Error reading TDC hepatocyte: {e}")

    # Build final
    result_df = pd.DataFrame(all_data)

    if len(result_df) > 0:
        logger.info(f"  Standardizing {len(result_df)} SMILES...")
        result_df['canonical_smiles'] = result_df['smiles'].apply(standardize_smiles)
        result_df = result_df[result_df['canonical_smiles'].notna()]

        descs = result_df['canonical_smiles'].apply(compute_descriptors).apply(pd.Series)
        result_df = pd.concat([result_df, descs], axis=1)

        mask = (result_df['mw'] >= 100) & (result_df['mw'] <= 900) & (result_df['heavy_atoms'] > 5)
        result_df = result_df[mask]

        result_df.to_csv(PROCESSED_DIR / "hepatocyte_all.csv", index=False)
        logger.info(f"  Saved hepatocyte dataset: {len(result_df)} records, {result_df['canonical_smiles'].nunique()} unique molecules")

        human = result_df[result_df['species'] == 'human']
        if len(human) > 0:
            human.to_csv(PROCESSED_DIR / "hepatocyte_human.csv", index=False)
            logger.info(f"  Human hepatocyte data: {len(human)} records, {human['canonical_smiles'].nunique()} unique molecules")

    return result_df


def process_cyp_panel():
    """Process CYP panel data (CYP1A2, CYP2C9, CYP2C19, CYP2D6) for selectivity analysis."""
    logger.info("=== Processing CYP panel data ===")

    all_data = []

    # TDC CYP binary datasets
    tdc_cyp_files = {
        'CYP1A2': 'tdc_cyp1a2_veith_proper.csv',
        'CYP2C9': 'tdc_cyp2c9_veith_proper.csv',
        'CYP2C19': 'tdc_cyp2c19_veith_proper.csv',
        'CYP2D6': 'tdc_cyp2d6_veith_proper.csv',
    }

    for cyp_name, filename in tdc_cyp_files.items():
        tdc_file = RAW_DIR / filename
        if tdc_file.exists():
            try:
                df = pd.read_csv(tdc_file)
                logger.info(f"  TDC {cyp_name}: {len(df)} records")

                smiles_col = next((c for c in df.columns if c.lower() in ['drug', 'smiles']), None)
                val_col = next((c for c in df.columns if c.lower() in ['y', 'label']), None)

                if smiles_col and val_col:
                    for _, row in df.iterrows():
                        if pd.notna(row[smiles_col]) and pd.notna(row[val_col]):
                            all_data.append({
                                'smiles': row[smiles_col],
                                'molecule_id': str(row.get('Drug_ID', row.get('drug_id', ''))),
                                'value': float(row[val_col]),
                                'value_type': 'binary_inhibition',
                                'unit': '0/1',
                                'cyp_isoform': cyp_name,
                                'source': 'TDC',
                            })
            except Exception as e:
                logger.warning(f"  Error reading TDC {cyp_name}: {e}")

    # ChEMBL CYP panel data (IC50/Ki from ChEMBL)
    chembl_panel_file = RAW_DIR / "chembl_cyp_panel.csv"
    if chembl_panel_file.exists():
        try:
            df = pd.read_csv(chembl_panel_file, low_memory=False)
            logger.info(f"  ChEMBL CYP panel: {len(df)} records")

            for _, row in df.iterrows():
                smiles = row.get('canonical_smiles')
                std_val = row.get('standard_value')
                if pd.isna(smiles) or pd.isna(std_val):
                    continue

                std_type = str(row.get('standard_type', ''))
                cyp = str(row.get('cyp_isoform', ''))

                if std_type in ['IC50', 'Ki'] and str(row.get('standard_units', '')) == 'nM':
                    all_data.append({
                        'smiles': smiles,
                        'molecule_id': row.get('molecule_chembl_id', ''),
                        'value': float(std_val),
                        'value_type': std_type,
                        'unit': 'nM',
                        'cyp_isoform': cyp,
                        'source': 'ChEMBL',
                    })
        except Exception as e:
            logger.warning(f"  Error reading ChEMBL CYP panel: {e}")

    result_df = pd.DataFrame(all_data)

    if len(result_df) > 0:
        logger.info(f"  Standardizing {len(result_df)} SMILES...")
        result_df['canonical_smiles'] = result_df['smiles'].apply(standardize_smiles)
        result_df = result_df[result_df['canonical_smiles'].notna()]

        descs = result_df['canonical_smiles'].apply(compute_descriptors).apply(pd.Series)
        result_df = pd.concat([result_df, descs], axis=1)

        mask = (result_df['mw'] >= 100) & (result_df['mw'] <= 900) & (result_df['heavy_atoms'] > 5)
        result_df = result_df[mask]

        result_df.to_csv(PROCESSED_DIR / "cyp_panel_all.csv", index=False)
        logger.info(f"  Saved CYP panel dataset: {len(result_df)} records, {result_df['canonical_smiles'].nunique()} unique molecules")

        # Save per-isoform files
        for cyp in result_df['cyp_isoform'].unique():
            subset = result_df[result_df['cyp_isoform'] == cyp]
            subset.to_csv(PROCESSED_DIR / f"cyp_{cyp.lower().replace(' ', '')}_all.csv", index=False)
            logger.info(f"    {cyp}: {len(subset)} records, {subset['canonical_smiles'].nunique()} unique molecules")
    else:
        logger.info("  No CYP panel data found")

    return result_df


def main():
    logger.info("Starting data processing and standardization")
    logger.info(f"Raw data dir: {RAW_DIR}")
    logger.info(f"Processed dir: {PROCESSED_DIR}")

    # List available raw files
    raw_files = list(RAW_DIR.glob("*.csv"))
    logger.info(f"Available raw files: {[f.name for f in raw_files]}")

    df_cyp = process_cyp3a4()
    df_micro = process_microsomal()
    df_hepato = process_hepatocyte()
    df_panel = process_cyp_panel()

    # Summary
    logger.info("\n" + "="*60)
    logger.info("PROCESSING SUMMARY")
    logger.info("="*60)
    for name, df in [("CYP3A4", df_cyp), ("Microsomal", df_micro), ("Hepatocyte", df_hepato), ("CYP Panel", df_panel)]:
        if len(df) > 0:
            logger.info(f"{name}: {len(df)} records, {df['canonical_smiles'].nunique()} unique molecules")
        else:
            logger.info(f"{name}: No data")
    logger.info("="*60)


if __name__ == '__main__':
    main()
