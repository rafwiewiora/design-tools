#!/usr/bin/env bash
set -euo pipefail

# Setup script for mmp-adme-database
# Downloads models, MMP databases, and Ketcher editor

REPO="rafwiewiora/mmp-adme-database"
RELEASE_TAG="v1.0"
KETCHER_VERSION="3.7.0"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR"

echo "=== MMP-ADME Database Setup ==="
echo ""

# --- 1. Download and extract models ---
if [ -d "models" ] && [ "$(ls models/*.pkl 2>/dev/null | wc -l)" -gt 0 ]; then
    echo "[models] Already present, skipping."
else
    echo "[models] Downloading trained ML models (58MB)..."
    mkdir -p models
    gh release download "$RELEASE_TAG" --repo "$REPO" --pattern "models.tar.gz" --output /tmp/mmp_models.tar.gz --clobber
    tar xzf /tmp/mmp_models.tar.gz
    rm /tmp/mmp_models.tar.gz
    echo "[models] Done — $(ls models/*.pkl | wc -l) model files extracted."
fi

# --- 2. Download and extract MMP databases ---
if [ -d "data/mmp_databases" ] && [ "$(ls data/mmp_databases/*.csv 2>/dev/null | wc -l)" -gt 0 ]; then
    echo "[mmp_databases] Already present, skipping."
else
    echo "[mmp_databases] Downloading MMP databases (417MB)..."
    mkdir -p data
    gh release download "$RELEASE_TAG" --repo "$REPO" --pattern "mmp_databases.tar.gz" --output /tmp/mmp_databases.tar.gz --clobber
    tar xzf /tmp/mmp_databases.tar.gz
    rm /tmp/mmp_databases.tar.gz
    echo "[mmp_databases] Done — $(ls data/mmp_databases/*.csv | wc -l) database files extracted."
fi

# --- 3. Download Ketcher standalone editor ---
if [ -d "webapp/static/ketcher/standalone/index.html" ] 2>/dev/null || [ -f "webapp/static/ketcher/standalone/index.html" ]; then
    echo "[ketcher] Already present, skipping."
else
    echo "[ketcher] Downloading Ketcher v${KETCHER_VERSION} standalone editor (68MB)..."
    mkdir -p webapp/static/ketcher
    KETCHER_URL="https://github.com/epam/ketcher/releases/download/v${KETCHER_VERSION}/ketcher-standalone-${KETCHER_VERSION}.zip"
    curl -L "$KETCHER_URL" -o /tmp/ketcher.zip
    unzip -qo /tmp/ketcher.zip -d webapp/static/ketcher/
    rm /tmp/ketcher.zip
    echo "[ketcher] Done."
fi

echo ""
echo "=== Setup complete ==="
echo ""
echo "To run the web app:"
echo "  cd webapp"
echo "  python app.py"
echo ""
echo "Note: First startup builds a fragment index cache (~30s)."
echo "Subsequent starts load from cache (~3s)."
