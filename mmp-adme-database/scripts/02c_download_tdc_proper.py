#!/usr/bin/env python
"""Download all relevant ADME datasets from TDC (Therapeutics Data Commons)."""

import logging
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "raw"


def main():
    from tdc.single_pred import ADME, Tox

    # CYP inhibition datasets
    cyp_datasets = {
        'CYP3A4_Veith': ('CYP3A4 inhibition Veith', 'tdc_cyp3a4_veith_proper.csv', Tox),
        'CYP2D6_Veith': ('CYP2D6 inhibition Veith', 'tdc_cyp2d6_veith_proper.csv', Tox),
        'CYP2C9_Veith': ('CYP2C9 inhibition Veith', 'tdc_cyp2c9_veith_proper.csv', Tox),
        'CYP2C19_Veith': ('CYP2C19 inhibition Veith', 'tdc_cyp2c19_veith_proper.csv', Tox),
        'CYP1A2_Veith': ('CYP1A2 inhibition Veith', 'tdc_cyp1a2_veith_proper.csv', Tox),
        'CYP3A4_Substrate_CarbonMangels': ('CYP3A4 substrate', 'tdc_cyp3a4_substrate.csv', Tox),
        'CYP2D6_Substrate_CarbonMangels': ('CYP2D6 substrate', 'tdc_cyp2d6_substrate.csv', Tox),
        'CYP2C9_Substrate_CarbonMangels': ('CYP2C9 substrate', 'tdc_cyp2c9_substrate.csv', Tox),
    }

    adme_datasets = {
        'Clearance_Microsome_AZ': ('Microsome clearance AZ', 'tdc_clearance_microsome_az_proper.csv', ADME),
        'Clearance_Hepatocyte_AZ': ('Hepatocyte clearance AZ', 'tdc_clearance_hepatocyte_az_proper.csv', ADME),
        'Half_Life_Obach': ('Half-life Obach', 'tdc_half_life_obach_proper.csv', ADME),
        'HLM': ('Human liver microsomes', 'tdc_hlm.csv', ADME),
        'RLM': ('Rat liver microsomes', 'tdc_rlm.csv', ADME),
    }

    all_datasets = {**cyp_datasets, **adme_datasets}

    for name, (desc, filename, cls) in all_datasets.items():
        logger.info(f"Downloading {desc} ({name})...")
        try:
            data = cls(name=name)
            df = data.get_data()
            output_file = OUTPUT_DIR / filename
            df.to_csv(output_file, index=False)
            logger.info(f"  Saved {len(df)} records to {output_file}")
            logger.info(f"  Columns: {list(df.columns)}")
            if 'Y' in df.columns:
                if df['Y'].nunique() <= 3:
                    logger.info(f"  Label distribution: {df['Y'].value_counts().to_dict()}")
                else:
                    logger.info(f"  Value stats: min={df['Y'].min():.3f}, max={df['Y'].max():.3f}, mean={df['Y'].mean():.3f}")
        except Exception as e:
            logger.warning(f"  Error downloading {name}: {e}")

    logger.info("TDC download complete!")


if __name__ == '__main__':
    main()
