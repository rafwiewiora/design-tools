#!/bin/bash
# Master pipeline for MMP-ADME database
# Usage: bash run_pipeline.sh

set -e

MICROMAMBA=/Users/rafal/.local/bin/micromamba
ENV=mmp-adme
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)/scripts"

run() {
    echo ""
    echo "========================================"
    echo "Running: $1"
    echo "========================================"
    $MICROMAMBA run -n $ENV python "$SCRIPTS_DIR/$1" 2>&1
}

echo "MMP-ADME Database Pipeline"
echo "=========================="
date

# Step 1: Download data (skip if already done)
if [ ! -f data/raw/chembl_cyp3a4_inhibition.csv ]; then
    run 01_download_chembl_data.py
else
    echo "Skipping ChEMBL download (data already exists)"
fi

if [ ! -f data/raw/tdc_cyp3a4_veith_proper.csv ]; then
    run 02b_download_tdc_data.py
else
    echo "Skipping TDC download (data already exists)"
fi

# Step 2: Process and standardize
run 03_process_and_standardize.py

# Step 3: Build MMP databases
run 04_build_mmp_database.py

# Step 4: Analyze and visualize
run 05_analyze_and_visualize.py

# Step 5: Generate reports
run 06_generate_reports.py

# Step 6: Medicinal chemistry insights
run 08_medchem_insights.py

# Step 7: Build ADME prediction models (XGBoost + LightGBM)
run 09_build_adme_models.py

# Step 8: Train Chemprop D-MPNN models
run 10_train_chemprop_models.py

# Step 9: Compare all models
run 11_compare_models.py

echo ""
echo "========================================"
echo "Pipeline complete!"
echo "========================================"
date
