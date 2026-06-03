#!/usr/bin/env python
"""
Download ADME data from PubChem BioAssay for MMP analysis.
Focus on CYP3A4 inhibition, microsomal stability, and hepatocyte stability.

Key PubChem BioAssays:
- AID 1851: qHTS for CYP3A4 inhibition (Tox21)
- AID 1346082: CYP3A4 inhibition (NCATS)
- AID 891: CYP panel Scripps
- Various microsomal/hepatocyte stability assays
"""

import os
import sys
import json
import time
import logging
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from io import StringIO

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


def download_bioassay_data(aid, description, max_records=None):
    """Download data from a PubChem BioAssay by AID."""
    logger.info(f"  Downloading AID {aid}: {description}")

    # Get assay description first
    try:
        desc_url = f"{PUBCHEM_BASE}/assay/aid/{aid}/description/JSON"
        resp = requests.get(desc_url, timeout=30)
        if resp.status_code == 200:
            desc_data = resp.json()
            assay_name = desc_data.get('PC_AssayContainer', [{}])[0].get(
                'assay', {}).get('descr', {}).get('name', 'Unknown')
            logger.info(f"    Assay name: {assay_name}")
    except Exception as e:
        logger.warning(f"    Could not get assay description: {e}")
        assay_name = description

    # Download the actual data as CSV
    try:
        data_url = f"{PUBCHEM_BASE}/assay/aid/{aid}/CSV"
        resp = requests.get(data_url, timeout=120)

        if resp.status_code == 200:
            df = pd.read_csv(StringIO(resp.text), low_memory=False)
            logger.info(f"    Downloaded {len(df)} records")

            # Get SIDs -> CIDs mapping and SMILES
            if 'PUBCHEM_SID' in df.columns:
                sids = df['PUBCHEM_SID'].dropna().astype(int).unique()
                logger.info(f"    Fetching SMILES for {len(sids)} substances...")

                # Get CIDs from SIDs in batches
                smiles_map = {}
                batch_size = 200
                for i in range(0, len(sids), batch_size):
                    batch = sids[i:i+batch_size]
                    sid_list = ','.join(str(s) for s in batch)
                    try:
                        smi_url = f"{PUBCHEM_BASE}/substance/sid/{sid_list}/property/IsomericSMILES,CanonicalSMILES,MolecularFormula/CSV"
                        smi_resp = requests.get(smi_url, timeout=60)
                        if smi_resp.status_code == 200:
                            smi_df = pd.read_csv(StringIO(smi_resp.text))
                            for _, row in smi_df.iterrows():
                                cid = row.get('CID')
                                smiles = row.get('IsomericSMILES') or row.get('CanonicalSMILES')
                                if pd.notna(cid) and pd.notna(smiles):
                                    smiles_map[int(cid)] = smiles
                    except Exception as e:
                        pass
                    time.sleep(0.3)

                if 'PUBCHEM_CID' in df.columns:
                    df['smiles'] = df['PUBCHEM_CID'].map(smiles_map)

            df['assay_aid'] = aid
            df['assay_name'] = assay_name
            return df
        else:
            logger.warning(f"    HTTP {resp.status_code} for AID {aid}")
            return pd.DataFrame()
    except Exception as e:
        logger.warning(f"    Error downloading AID {aid}: {e}")
        return pd.DataFrame()


def search_pubchem_assays(query):
    """Search PubChem for assays matching a query."""
    logger.info(f"  Searching PubChem assays for: '{query}'")
    try:
        url = f"{PUBCHEM_BASE}/assay/type/all/searchdescription/{query}/aids/JSON"
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            aids = data.get('IdentifierList', {}).get('AID', [])
            logger.info(f"    Found {len(aids)} assays")
            return aids[:20]  # Limit to top 20
        return []
    except Exception as e:
        logger.warning(f"    Search error: {e}")
        return []


def fetch_pubchem_cyp3a4():
    """Fetch CYP3A4 inhibition data from PubChem."""
    logger.info("=== Fetching PubChem CYP3A4 data ===")

    # Known important CYP3A4 assays
    known_aids = {
        1851: "Tox21 qHTS CYP3A4 inhibition",
        1346082: "NCATS CYP3A4 inhibition",
        884: "CYP3A4 Scripps",
        1346083: "NCATS CYP3A4 (testosterone substrate)",
        1346084: "NCATS CYP3A4 (midazolam substrate)",
    }

    all_dfs = []
    for aid, desc in known_aids.items():
        df = download_bioassay_data(aid, desc)
        if len(df) > 0:
            all_dfs.append(df)
        time.sleep(1)

    # Also search for more assays
    search_aids = search_pubchem_assays("CYP3A4 inhibition")
    for aid in search_aids:
        if aid not in known_aids:
            df = download_bioassay_data(aid, f"PubChem search result AID {aid}")
            if len(df) > 0:
                all_dfs.append(df)
            time.sleep(1)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        output_file = OUTPUT_DIR / "pubchem_cyp3a4.csv"
        combined.to_csv(output_file, index=False)
        logger.info(f"Saved {len(combined)} PubChem CYP3A4 records to {output_file}")
        return combined

    return pd.DataFrame()


def fetch_pubchem_microsomal():
    """Fetch microsomal stability data from PubChem."""
    logger.info("=== Fetching PubChem microsomal stability data ===")

    # Search for microsomal stability assays
    queries = [
        "microsomal stability",
        "liver microsome clearance",
        "HLM stability",
        "microsomal half-life",
    ]

    all_aids = set()
    for q in queries:
        aids = search_pubchem_assays(q)
        all_aids.update(aids)
        time.sleep(0.5)

    logger.info(f"Total unique microsomal assays found: {len(all_aids)}")

    all_dfs = []
    for aid in list(all_aids)[:30]:  # Limit to avoid too many API calls
        df = download_bioassay_data(aid, f"Microsomal assay AID {aid}")
        if len(df) > 0:
            all_dfs.append(df)
        time.sleep(1)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        output_file = OUTPUT_DIR / "pubchem_microsomal.csv"
        combined.to_csv(output_file, index=False)
        logger.info(f"Saved {len(combined)} PubChem microsomal records to {output_file}")
        return combined

    return pd.DataFrame()


def fetch_pubchem_hepatocyte():
    """Fetch hepatocyte stability data from PubChem."""
    logger.info("=== Fetching PubChem hepatocyte stability data ===")

    queries = [
        "hepatocyte stability",
        "hepatocyte clearance",
        "hepatocyte metabolic stability",
    ]

    all_aids = set()
    for q in queries:
        aids = search_pubchem_assays(q)
        all_aids.update(aids)
        time.sleep(0.5)

    logger.info(f"Total unique hepatocyte assays found: {len(all_aids)}")

    all_dfs = []
    for aid in list(all_aids)[:30]:
        df = download_bioassay_data(aid, f"Hepatocyte assay AID {aid}")
        if len(df) > 0:
            all_dfs.append(df)
        time.sleep(1)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        output_file = OUTPUT_DIR / "pubchem_hepatocyte.csv"
        combined.to_csv(output_file, index=False)
        logger.info(f"Saved {len(combined)} PubChem hepatocyte records to {output_file}")
        return combined

    return pd.DataFrame()


def download_openadmet_data():
    """
    Download data from the OpenADMET consortium / TDC (Therapeutics Data Commons).
    TDC provides curated ADME datasets.
    """
    logger.info("=== Downloading OpenADMET / TDC datasets ===")

    # TDC datasets available via direct URLs
    tdc_datasets = {
        'cyp3a4_veith': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/4159648',
            'description': 'CYP3A4 inhibition (Veith et al.)',
            'filename': 'tdc_cyp3a4_veith.csv'
        },
        'cyp2d6_veith': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/4159652',
            'description': 'CYP2D6 inhibition (Veith et al.)',
            'filename': 'tdc_cyp2d6_veith.csv'
        },
        'cyp2c9_veith': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/4159650',
            'description': 'CYP2C9 inhibition (Veith et al.)',
            'filename': 'tdc_cyp2c9_veith.csv'
        },
        'cyp2c19_veith': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/4159649',
            'description': 'CYP2C19 inhibition (Veith et al.)',
            'filename': 'tdc_cyp2c19_veith.csv'
        },
        'cyp1a2_veith': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/4159647',
            'description': 'CYP1A2 inhibition (Veith et al.)',
            'filename': 'tdc_cyp1a2_veith.csv'
        },
    }

    # Also try TDC Python package datasets
    # These are from the Veith et al. Tox21 CYP panel
    for name, info in tdc_datasets.items():
        logger.info(f"  Downloading {info['description']}...")
        try:
            resp = requests.get(info['url'], timeout=120)
            if resp.status_code == 200:
                output_file = OUTPUT_DIR / info['filename']
                with open(output_file, 'wb') as f:
                    f.write(resp.content)
                # Try reading to verify
                try:
                    df = pd.read_csv(output_file)
                    logger.info(f"    Downloaded {len(df)} records")
                except:
                    # May be tab-separated
                    try:
                        df = pd.read_csv(output_file, sep='\t')
                        logger.info(f"    Downloaded {len(df)} records (TSV)")
                    except:
                        logger.info(f"    Downloaded file (format unknown), size: {os.path.getsize(output_file)} bytes")
            else:
                logger.warning(f"    HTTP {resp.status_code}")
        except Exception as e:
            logger.warning(f"    Error: {e}")
        time.sleep(0.5)

    # Try to download HLM/hepatocyte data from TDC
    tdc_adme = {
        'half_life_obach': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/4159688',
            'description': 'Half-life (Obach et al.)',
            'filename': 'tdc_half_life_obach.csv'
        },
        'clearance_hepatocyte_az': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/4159680',
            'description': 'Hepatocyte clearance (AstraZeneca)',
            'filename': 'tdc_clearance_hepatocyte_az.csv'
        },
        'clearance_microsome_az': {
            'url': 'https://dataverse.harvard.edu/api/access/datafile/4159681',
            'description': 'Microsome clearance (AstraZeneca)',
            'filename': 'tdc_clearance_microsome_az.csv'
        },
    }

    for name, info in tdc_adme.items():
        logger.info(f"  Downloading {info['description']}...")
        try:
            resp = requests.get(info['url'], timeout=120)
            if resp.status_code == 200:
                output_file = OUTPUT_DIR / info['filename']
                with open(output_file, 'wb') as f:
                    f.write(resp.content)
                try:
                    df = pd.read_csv(output_file)
                    logger.info(f"    Downloaded {len(df)} records")
                except:
                    try:
                        df = pd.read_csv(output_file, sep='\t')
                        logger.info(f"    Downloaded {len(df)} records (TSV)")
                    except:
                        logger.info(f"    Downloaded, size: {os.path.getsize(output_file)} bytes")
            else:
                logger.warning(f"    HTTP {resp.status_code}")
        except Exception as e:
            logger.warning(f"    Error: {e}")
        time.sleep(0.5)


def main():
    logger.info("Starting PubChem / OpenADMET data download")
    logger.info(f"Output directory: {OUTPUT_DIR}")

    # PubChem downloads
    fetch_pubchem_cyp3a4()
    fetch_pubchem_microsomal()
    fetch_pubchem_hepatocyte()

    # OpenADMET / TDC downloads
    download_openadmet_data()

    logger.info("\nPubChem/OpenADMET download complete!")


if __name__ == '__main__':
    main()
