#!/usr/bin/env python
"""
Download ADME data from ChEMBL for MMP analysis.
Targets:
  1. CYP3A4 inhibition (CHEMBL340)
  2. Microsomal stability (HLM/RLM clearance, t1/2)
  3. Hepatocyte stability (clearance, t1/2)
"""

import os
import sys
import json
import time
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from chembl_webresource_client.new_client import new_client

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_cyp3a4_inhibition():
    """
    Fetch CYP3A4 inhibition data from ChEMBL.
    Target: CHEMBL340 (CYP3A4)
    Activity types: IC50, Ki, Inhibition (%)
    """
    logger.info("=== Fetching CYP3A4 inhibition data ===")

    activity = new_client.activity
    target = new_client.target

    # CYP3A4 target ID
    cyp3a4_chembl_id = 'CHEMBL340'

    # Fetch activities for CYP3A4
    logger.info(f"Querying activities for {cyp3a4_chembl_id}...")

    all_records = []

    # Get IC50 data
    for activity_type in ['IC50', 'Ki', 'Inhibition', 'AC50']:
        logger.info(f"  Fetching {activity_type} data...")
        try:
            acts = activity.filter(
                target_chembl_id=cyp3a4_chembl_id,
                standard_type=activity_type,
                assay_type='B'  # Binding assays
            ).only([
                'molecule_chembl_id', 'canonical_smiles',
                'standard_type', 'standard_value', 'standard_units',
                'standard_relation', 'pchembl_value',
                'assay_chembl_id', 'assay_description',
                'document_chembl_id', 'src_id'
            ])

            records = list(acts)
            logger.info(f"    Found {len(records)} {activity_type} records")
            all_records.extend(records)
        except Exception as e:
            logger.warning(f"    Error fetching {activity_type}: {e}")

    # Also get functional assay data
    for activity_type in ['IC50', 'Inhibition', 'AC50']:
        logger.info(f"  Fetching functional {activity_type} data...")
        try:
            acts = activity.filter(
                target_chembl_id=cyp3a4_chembl_id,
                standard_type=activity_type,
                assay_type='F'  # Functional assays
            ).only([
                'molecule_chembl_id', 'canonical_smiles',
                'standard_type', 'standard_value', 'standard_units',
                'standard_relation', 'pchembl_value',
                'assay_chembl_id', 'assay_description',
                'document_chembl_id', 'src_id'
            ])

            records = list(acts)
            logger.info(f"    Found {len(records)} functional {activity_type} records")
            all_records.extend(records)
        except Exception as e:
            logger.warning(f"    Error fetching functional {activity_type}: {e}")

    df = pd.DataFrame(all_records)

    if len(df) > 0:
        # Remove duplicates
        df = df.drop_duplicates(subset=['molecule_chembl_id', 'standard_type', 'standard_value', 'assay_chembl_id'])
        logger.info(f"Total CYP3A4 records after dedup: {len(df)}")

        # Save
        output_file = OUTPUT_DIR / "chembl_cyp3a4_inhibition.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"Saved to {output_file}")
    else:
        logger.warning("No CYP3A4 data found!")

    return df


def fetch_cyp_panel():
    """
    Also fetch other CYP isoforms for cross-reference:
    CYP1A2 (CHEMBL1741), CYP2C9 (CHEMBL3397), CYP2C19 (CHEMBL3622), CYP2D6 (CHEMBL289)
    """
    logger.info("=== Fetching CYP panel data ===")

    activity = new_client.activity

    cyp_targets = {
        'CYP1A2': 'CHEMBL1741',
        'CYP2C9': 'CHEMBL3397',
        'CYP2C19': 'CHEMBL3622',
        'CYP2D6': 'CHEMBL289',
    }

    all_records = []

    for cyp_name, chembl_id in cyp_targets.items():
        logger.info(f"  Fetching {cyp_name} ({chembl_id})...")
        try:
            acts = activity.filter(
                target_chembl_id=chembl_id,
                standard_type__in=['IC50', 'Ki', 'Inhibition'],
            ).only([
                'molecule_chembl_id', 'canonical_smiles',
                'standard_type', 'standard_value', 'standard_units',
                'standard_relation', 'pchembl_value',
                'assay_chembl_id', 'assay_description',
                'target_chembl_id',
                'document_chembl_id'
            ])

            records = list(acts)
            for r in records:
                r['cyp_isoform'] = cyp_name
            logger.info(f"    Found {len(records)} records for {cyp_name}")
            all_records.extend(records)
        except Exception as e:
            logger.warning(f"    Error fetching {cyp_name}: {e}")

    df = pd.DataFrame(all_records)

    if len(df) > 0:
        df = df.drop_duplicates(subset=['molecule_chembl_id', 'standard_type', 'standard_value', 'assay_chembl_id'])
        logger.info(f"Total CYP panel records after dedup: {len(df)}")

        output_file = OUTPUT_DIR / "chembl_cyp_panel.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"Saved to {output_file}")

    return df


def fetch_microsomal_stability():
    """
    Fetch microsomal stability data from ChEMBL.
    Search by assay description keywords for HLM/RLM data.
    Activity types: CLint, T1/2, Stability (%)
    """
    logger.info("=== Fetching microsomal stability data ===")

    assay_client = new_client.assay
    activity = new_client.activity

    # Search for microsomal stability assays
    search_terms = [
        'microsomal stability',
        'liver microsome',
        'hepatic microsome',
        'microsomal clearance',
        'microsomal half-life',
        'HLM stability',
        'RLM stability',
        'human liver microsomes',
        'rat liver microsomes',
        'mouse liver microsomes',
    ]

    assay_ids = set()

    for term in search_terms:
        logger.info(f"  Searching assays for '{term}'...")
        try:
            assays = assay_client.filter(
                description__icontains=term,
                assay_type='A'  # ADME assays
            ).only(['assay_chembl_id', 'description', 'assay_type'])

            found = list(assays)
            logger.info(f"    Found {len(found)} assays")
            for a in found:
                assay_ids.add(a['assay_chembl_id'])
        except Exception as e:
            logger.warning(f"    Error searching '{term}': {e}")

    logger.info(f"Total unique microsomal assays found: {len(assay_ids)}")

    # Now fetch activities for these assays in batches
    all_records = []
    assay_list = list(assay_ids)
    batch_size = 50

    for i in range(0, len(assay_list), batch_size):
        batch = assay_list[i:i+batch_size]
        logger.info(f"  Fetching activities for assay batch {i//batch_size + 1}/{(len(assay_list) + batch_size - 1)//batch_size}...")
        try:
            acts = activity.filter(
                assay_chembl_id__in=batch
            ).only([
                'molecule_chembl_id', 'canonical_smiles',
                'standard_type', 'standard_value', 'standard_units',
                'standard_relation', 'pchembl_value',
                'assay_chembl_id', 'assay_description',
                'document_chembl_id'
            ])

            records = list(acts)
            logger.info(f"    Got {len(records)} records")
            all_records.extend(records)
        except Exception as e:
            logger.warning(f"    Error fetching batch: {e}")

        time.sleep(0.5)  # Be nice to the API

    df = pd.DataFrame(all_records)

    if len(df) > 0:
        df = df.drop_duplicates(subset=['molecule_chembl_id', 'standard_type', 'standard_value', 'assay_chembl_id'])
        logger.info(f"Total microsomal stability records after dedup: {len(df)}")

        output_file = OUTPUT_DIR / "chembl_microsomal_stability.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"Saved to {output_file}")

    return df


def fetch_hepatocyte_stability():
    """
    Fetch hepatocyte stability data from ChEMBL.
    Search by assay description keywords for hepatocyte clearance data.
    """
    logger.info("=== Fetching hepatocyte stability data ===")

    assay_client = new_client.assay
    activity = new_client.activity

    search_terms = [
        'hepatocyte stability',
        'hepatocyte clearance',
        'hepatocyte intrinsic clearance',
        'hepatocyte half-life',
        'hepatocyte metabolic stability',
        'human hepatocyte',
        'rat hepatocyte',
        'mouse hepatocyte',
        'cryopreserved hepatocyte',
    ]

    assay_ids = set()

    for term in search_terms:
        logger.info(f"  Searching assays for '{term}'...")
        try:
            assays = assay_client.filter(
                description__icontains=term,
                assay_type='A'  # ADME assays
            ).only(['assay_chembl_id', 'description', 'assay_type'])

            found = list(assays)
            logger.info(f"    Found {len(found)} assays")
            for a in found:
                assay_ids.add(a['assay_chembl_id'])
        except Exception as e:
            logger.warning(f"    Error searching '{term}': {e}")

    logger.info(f"Total unique hepatocyte assays found: {len(assay_ids)}")

    # Fetch activities
    all_records = []
    assay_list = list(assay_ids)
    batch_size = 50

    for i in range(0, len(assay_list), batch_size):
        batch = assay_list[i:i+batch_size]
        logger.info(f"  Fetching activities for assay batch {i//batch_size + 1}/{(len(assay_list) + batch_size - 1)//batch_size}...")
        try:
            acts = activity.filter(
                assay_chembl_id__in=batch
            ).only([
                'molecule_chembl_id', 'canonical_smiles',
                'standard_type', 'standard_value', 'standard_units',
                'standard_relation', 'pchembl_value',
                'assay_chembl_id', 'assay_description',
                'document_chembl_id'
            ])

            records = list(acts)
            logger.info(f"    Got {len(records)} records")
            all_records.extend(records)
        except Exception as e:
            logger.warning(f"    Error fetching batch: {e}")

        time.sleep(0.5)

    df = pd.DataFrame(all_records)

    if len(df) > 0:
        df = df.drop_duplicates(subset=['molecule_chembl_id', 'standard_type', 'standard_value', 'assay_chembl_id'])
        logger.info(f"Total hepatocyte stability records after dedup: {len(df)}")

        output_file = OUTPUT_DIR / "chembl_hepatocyte_stability.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"Saved to {output_file}")

    return df


def main():
    logger.info("Starting ChEMBL data download for MMP-ADME database")
    logger.info(f"Output directory: {OUTPUT_DIR}")

    # 1. CYP3A4 inhibition
    df_cyp3a4 = fetch_cyp3a4_inhibition()

    # 2. CYP panel (other isoforms)
    df_cyp_panel = fetch_cyp_panel()

    # 3. Microsomal stability
    df_micro = fetch_microsomal_stability()

    # 4. Hepatocyte stability
    df_hepato = fetch_hepatocyte_stability()

    # Summary
    logger.info("\n" + "="*60)
    logger.info("DOWNLOAD SUMMARY")
    logger.info("="*60)
    logger.info(f"CYP3A4 inhibition:     {len(df_cyp3a4):>8,} records")
    logger.info(f"CYP panel:             {len(df_cyp_panel):>8,} records")
    logger.info(f"Microsomal stability:  {len(df_micro):>8,} records")
    logger.info(f"Hepatocyte stability:  {len(df_hepato):>8,} records")
    logger.info(f"TOTAL:                 {len(df_cyp3a4) + len(df_cyp_panel) + len(df_micro) + len(df_hepato):>8,} records")
    logger.info("="*60)

    # Save summary stats
    summary = {
        'cyp3a4_records': len(df_cyp3a4),
        'cyp3a4_unique_molecules': df_cyp3a4['molecule_chembl_id'].nunique() if len(df_cyp3a4) > 0 else 0,
        'cyp_panel_records': len(df_cyp_panel),
        'microsomal_records': len(df_micro),
        'microsomal_unique_molecules': df_micro['molecule_chembl_id'].nunique() if len(df_micro) > 0 else 0,
        'hepatocyte_records': len(df_hepato),
        'hepatocyte_unique_molecules': df_hepato['molecule_chembl_id'].nunique() if len(df_hepato) > 0 else 0,
    }

    with open(OUTPUT_DIR / "download_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info("Done!")


if __name__ == '__main__':
    main()
