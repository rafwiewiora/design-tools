#!/usr/bin/env python
"""
Fast ChEMBL download using REST API directly with large page sizes (1000/page).
Replaces the slow chembl_webresource_client approach (20/page).
Downloads: CYP panel, microsomal stability, hepatocyte stability.
(CYP3A4 already downloaded to chembl_cyp3a4_inhibition.csv)
"""

import json
import logging
import time
import requests
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
SESSION = requests.Session()
SESSION.headers.update({'Accept': 'application/json'})

FIELDS = [
    'molecule_chembl_id', 'canonical_smiles',
    'standard_type', 'standard_value', 'standard_units',
    'standard_relation', 'pchembl_value',
    'assay_chembl_id', 'assay_description',
    'target_chembl_id', 'document_chembl_id'
]


def fetch_activities(params, max_records=None):
    """Fetch activities from ChEMBL REST API with large page size."""
    all_records = []
    offset = 0
    limit = 1000

    while True:
        p = dict(params)
        p['limit'] = limit
        p['offset'] = offset
        p['format'] = 'json'

        for attempt in range(3):
            try:
                resp = SESSION.get(f"{BASE_URL}/activity.json", params=p, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as e:
                logger.warning(f"  Attempt {attempt+1} failed at offset {offset}: {e}")
                time.sleep(5 * (attempt + 1))
                if attempt == 2:
                    logger.error(f"  Giving up at offset {offset}")
                    return all_records

        activities = data.get('activities', [])
        if not activities:
            break

        all_records.extend(activities)
        logger.info(f"  Fetched {len(all_records)} records (offset {offset})")

        if max_records and len(all_records) >= max_records:
            break

        page_meta = data.get('page_meta', {})
        if not page_meta.get('next'):
            break

        offset += limit
        time.sleep(0.3)

    return all_records


def fetch_assays(params):
    """Fetch assays from ChEMBL REST API."""
    all_assays = []
    offset = 0
    limit = 1000

    while True:
        p = dict(params)
        p['limit'] = limit
        p['offset'] = offset
        p['format'] = 'json'

        for attempt in range(3):
            try:
                resp = SESSION.get(f"{BASE_URL}/assay.json", params=p, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as e:
                logger.warning(f"  Attempt {attempt+1} failed: {e}")
                time.sleep(5 * (attempt + 1))
                if attempt == 2:
                    return all_assays

        assays = data.get('assays', [])
        if not assays:
            break

        all_assays.extend(assays)
        logger.info(f"  Found {len(all_assays)} assays so far")

        page_meta = data.get('page_meta', {})
        if not page_meta.get('next'):
            break

        offset += limit
        time.sleep(0.3)

    return all_assays


def fetch_cyp_panel():
    """Fetch CYP panel data: CYP1A2, CYP2C9, CYP2C19, CYP2D6."""
    logger.info("=== Fetching CYP panel data ===")

    cyp_targets = {
        'CYP1A2': 'CHEMBL1741',
        'CYP2C9': 'CHEMBL3397',
        'CYP2C19': 'CHEMBL3622',
        'CYP2D6': 'CHEMBL289',
    }

    all_records = []

    for cyp_name, chembl_id in cyp_targets.items():
        logger.info(f"  Fetching {cyp_name} ({chembl_id})...")

        params = {
            'target_chembl_id': chembl_id,
            'standard_type__in': 'IC50,Ki,Inhibition,AC50',
        }
        records = fetch_activities(params)

        for r in records:
            r['cyp_isoform'] = cyp_name

        logger.info(f"    Total: {len(records)} records for {cyp_name}")
        all_records.extend(records)

    df = pd.DataFrame(all_records)
    if len(df) > 0:
        df = df.drop_duplicates(subset=['molecule_chembl_id', 'standard_type', 'standard_value', 'assay_chembl_id'])
        logger.info(f"CYP panel total after dedup: {len(df)} records")

        output_file = OUTPUT_DIR / "chembl_cyp_panel.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"Saved to {output_file}")
    else:
        logger.warning("No CYP panel data found")

    return df


def fetch_microsomal_stability():
    """Fetch microsomal stability data via assay description search."""
    logger.info("=== Fetching microsomal stability data ===")

    search_terms = [
        'microsomal stability',
        'liver microsome',
        'hepatic microsome',
        'microsomal clearance',
        'human liver microsomes',
        'HLM stability',
        'rat liver microsomes',
    ]

    assay_ids = set()
    for term in search_terms:
        logger.info(f"  Searching assays for '{term}'...")
        params = {
            'description__icontains': term,
            'assay_type': 'A',
        }
        assays = fetch_assays(params)
        for a in assays:
            assay_ids.add(a['assay_chembl_id'])
        logger.info(f"    Running total: {len(assay_ids)} unique assays")

    logger.info(f"Total unique microsomal assays: {len(assay_ids)}")

    all_records = []
    assay_list = sorted(assay_ids)
    batch_size = 100

    for i in range(0, len(assay_list), batch_size):
        batch = assay_list[i:i+batch_size]
        batch_str = ','.join(batch)
        logger.info(f"  Fetching activities batch {i//batch_size + 1}/{(len(assay_list) + batch_size - 1)//batch_size} ({len(batch)} assays)...")

        params = {
            'assay_chembl_id__in': batch_str,
        }
        records = fetch_activities(params)
        all_records.extend(records)
        logger.info(f"    Running total: {len(all_records)} records")

    df = pd.DataFrame(all_records)
    if len(df) > 0:
        df = df.drop_duplicates(subset=['molecule_chembl_id', 'standard_type', 'standard_value', 'assay_chembl_id'])
        logger.info(f"Microsomal stability total after dedup: {len(df)} records")

        output_file = OUTPUT_DIR / "chembl_microsomal_stability.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"Saved to {output_file}")
    else:
        logger.warning("No microsomal stability data found")

    return df


def fetch_hepatocyte_stability():
    """Fetch hepatocyte stability data via assay description search."""
    logger.info("=== Fetching hepatocyte stability data ===")

    search_terms = [
        'hepatocyte stability',
        'hepatocyte clearance',
        'hepatocyte intrinsic clearance',
        'human hepatocyte',
        'rat hepatocyte',
        'cryopreserved hepatocyte',
        'hepatocyte metabolic',
    ]

    assay_ids = set()
    for term in search_terms:
        logger.info(f"  Searching assays for '{term}'...")
        params = {
            'description__icontains': term,
            'assay_type': 'A',
        }
        assays = fetch_assays(params)
        for a in assays:
            assay_ids.add(a['assay_chembl_id'])
        logger.info(f"    Running total: {len(assay_ids)} unique assays")

    logger.info(f"Total unique hepatocyte assays: {len(assay_ids)}")

    all_records = []
    assay_list = sorted(assay_ids)
    batch_size = 100

    for i in range(0, len(assay_list), batch_size):
        batch = assay_list[i:i+batch_size]
        batch_str = ','.join(batch)
        logger.info(f"  Fetching activities batch {i//batch_size + 1}/{(len(assay_list) + batch_size - 1)//batch_size} ({len(batch)} assays)...")

        params = {
            'assay_chembl_id__in': batch_str,
        }
        records = fetch_activities(params)
        all_records.extend(records)
        logger.info(f"    Running total: {len(all_records)} records")

    df = pd.DataFrame(all_records)
    if len(df) > 0:
        df = df.drop_duplicates(subset=['molecule_chembl_id', 'standard_type', 'standard_value', 'assay_chembl_id'])
        logger.info(f"Hepatocyte stability total after dedup: {len(df)} records")

        output_file = OUTPUT_DIR / "chembl_hepatocyte_stability.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"Saved to {output_file}")
    else:
        logger.warning("No hepatocyte stability data found")

    return df


def main():
    logger.info("Fast ChEMBL data download (1000 records/page)")
    logger.info(f"Output directory: {OUTPUT_DIR}")

    # CYP3A4 already downloaded (19,881 records)
    logger.info("CYP3A4 data already exists - skipping")

    # CYP panel
    df_panel = fetch_cyp_panel()

    # Microsomal stability
    df_micro = fetch_microsomal_stability()

    # Hepatocyte stability
    df_hepato = fetch_hepatocyte_stability()

    # Summary
    logger.info("\n" + "="*60)
    logger.info("DOWNLOAD SUMMARY")
    logger.info("="*60)
    logger.info(f"CYP panel:             {len(df_panel):>8,} records")
    logger.info(f"Microsomal stability:  {len(df_micro):>8,} records")
    logger.info(f"Hepatocyte stability:  {len(df_hepato):>8,} records")
    logger.info("="*60)

    summary = {
        'cyp_panel_records': len(df_panel),
        'microsomal_records': len(df_micro),
        'hepatocyte_records': len(df_hepato),
    }
    with open(OUTPUT_DIR / "chembl_fast_download_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info("Done!")


if __name__ == '__main__':
    main()
