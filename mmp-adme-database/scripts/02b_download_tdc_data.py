#!/usr/bin/env python
"""
Download ADME datasets from Therapeutics Data Commons (TDC).
Uses the PyTDC package to get properly formatted data.
"""

import os
import logging
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_tdc_datasets():
    """Download all relevant ADME datasets from TDC."""

    try:
        from tdc.single_pred import ADME, Tox
    except ImportError:
        logger.error("PyTDC not available. Trying direct download...")
        download_tdc_direct()
        return

    # CYP inhibition datasets (from Tox module in TDC)
    cyp_datasets = {
        'CYP3A4_Veith': ('CYP3A4 inhibition (Veith et al., 12k compounds)', 'tdc_cyp3a4_veith_proper.csv'),
        'CYP2D6_Veith': ('CYP2D6 inhibition (Veith et al.)', 'tdc_cyp2d6_veith_proper.csv'),
        'CYP2C9_Veith': ('CYP2C9 inhibition (Veith et al.)', 'tdc_cyp2c9_veith_proper.csv'),
        'CYP2C19_Veith': ('CYP2C19 inhibition (Veith et al.)', 'tdc_cyp2c19_veith_proper.csv'),
        'CYP1A2_Veith': ('CYP1A2 inhibition (Veith et al.)', 'tdc_cyp1a2_veith_proper.csv'),
        'CYP3A4_Substrate_CarbonMangels': ('CYP3A4 substrate (CarbonMangels)', 'tdc_cyp3a4_substrate.csv'),
        'CYP2D6_Substrate_CarbonMangels': ('CYP2D6 substrate (CarbonMangels)', 'tdc_cyp2d6_substrate.csv'),
        'CYP2C9_Substrate_CarbonMangels': ('CYP2C9 substrate (CarbonMangels)', 'tdc_cyp2c9_substrate.csv'),
    }

    for name, (desc, filename) in cyp_datasets.items():
        logger.info(f"Downloading {desc}...")
        try:
            data = Tox(name=name)
            df = data.get_data()
            output_file = OUTPUT_DIR / filename
            df.to_csv(output_file, index=False)
            logger.info(f"  Saved {len(df)} records to {output_file}")
            logger.info(f"  Columns: {list(df.columns)}")
            if 'Y' in df.columns:
                logger.info(f"  Label distribution: {df['Y'].value_counts().to_dict()}")
        except Exception as e:
            logger.warning(f"  Error downloading {name}: {e}")

    # ADME datasets
    adme_datasets = {
        'HLM': ('Human liver microsomal stability', 'tdc_hlm.csv'),
        'RLM': ('Rat liver microsomal stability', 'tdc_rlm.csv'),
        'Half_Life_Obach': ('Half-life (Obach et al.)', 'tdc_half_life_obach_proper.csv'),
        'Clearance_Hepatocyte_AZ': ('Hepatocyte clearance (AstraZeneca)', 'tdc_clearance_hepatocyte_az_proper.csv'),
        'Clearance_Microsome_AZ': ('Microsome clearance (AstraZeneca)', 'tdc_clearance_microsome_az_proper.csv'),
    }

    for name, (desc, filename) in adme_datasets.items():
        logger.info(f"Downloading {desc}...")
        try:
            data = ADME(name=name)
            df = data.get_data()
            output_file = OUTPUT_DIR / filename
            df.to_csv(output_file, index=False)
            logger.info(f"  Saved {len(df)} records to {output_file}")
            logger.info(f"  Columns: {list(df.columns)}")
            if 'Y' in df.columns:
                logger.info(f"  Value stats: min={df['Y'].min():.3f}, max={df['Y'].max():.3f}, "
                           f"mean={df['Y'].mean():.3f}, median={df['Y'].median():.3f}")
        except Exception as e:
            logger.warning(f"  Error downloading {name}: {e}")


def download_tdc_direct():
    """Fallback: download TDC data via direct URLs."""
    import requests

    # Known working TDC data URLs (from GitHub)
    urls = {
        'tdc_cyp3a4_veith_proper.csv': 'https://raw.githubusercontent.com/mims-harvard/TDC/main/tdc/metadata/resources/cyp3a4_veith.csv',
        'tdc_clearance_microsome_az_proper.csv': 'https://raw.githubusercontent.com/mims-harvard/TDC/main/tdc/metadata/resources/clearance_microsome_az.csv',
        'tdc_clearance_hepatocyte_az_proper.csv': 'https://raw.githubusercontent.com/mims-harvard/TDC/main/tdc/metadata/resources/clearance_hepatocyte_az.csv',
        'tdc_half_life_obach_proper.csv': 'https://raw.githubusercontent.com/mims-harvard/TDC/main/tdc/metadata/resources/half_life_obach.csv',
    }

    for filename, url in urls.items():
        logger.info(f"Downloading {filename} from {url}...")
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 200:
                output_file = OUTPUT_DIR / filename
                with open(output_file, 'wb') as f:
                    f.write(resp.content)
                df = pd.read_csv(output_file)
                logger.info(f"  Downloaded {len(df)} records")
            else:
                logger.warning(f"  HTTP {resp.status_code}")
        except Exception as e:
            logger.warning(f"  Error: {e}")


if __name__ == '__main__':
    download_tdc_datasets()
