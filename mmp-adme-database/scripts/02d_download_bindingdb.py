#!/usr/bin/env python
"""Download CYP3A4 inhibition data from BindingDB.

Strategy:
  1. Try the BindingDB REST API for target-specific data (fast if it works).
  2. If the REST API times out or fails, download a BindingDB TSV subset
     and filter for CYP3A4 (UniProt P08684) rows locally.

BindingDB download page: https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp
REST API docs: https://www.bindingdb.org/rwd/bind/BindingDBRESTfulAPI.jsp
CYP3A4 UniProt ID: P08684
"""

import io
import json
import logging
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "raw"

# CYP3A4 identifiers
CYP3A4_UNIPROT = "P08684"
CYP3A4_SEARCH_TERMS = [
    "CYP3A4",
    "Cytochrome P450 3A4",
    "P08684",
    "cytochrome p450 3a4",
    "cyp3a4",
]

# BindingDB URLs
BINDINGDB_REST_BASE = "https://bindingdb.org/rest"
BINDINGDB_DOWNLOAD_BASE = "https://www.bindingdb.org/rwd/bind/downloads"

# TSV subsets ordered by size (smallest first) - dated Feb 2026
BINDINGDB_TSV_SUBSETS = [
    "BindingDB_BindingDB_Articles_202602_tsv.zip",  # ~18 MB, BindingDB's own curated articles
]


def attempt_rest_api(uniprot_id: str, cutoff_nm: int = 10000, timeout: int = 90) -> pd.DataFrame | None:
    """Try the BindingDB REST API to get ligands by UniProt ID.

    The REST API can time out for targets with many ligands (like CYP3A4),
    so we use a moderate timeout and treat failure as expected.
    """
    url = (
        f"{BINDINGDB_REST_BASE}/getLigandsByUniprot"
        f"?uniprot={uniprot_id};{cutoff_nm}"
        f"&response=application/json"
    )

    logger.info(f"Querying BindingDB REST API for UniProt {uniprot_id} (cutoff={cutoff_nm} nM)")
    logger.info(f"  URL: {url}")

    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        logger.warning(f"REST API timed out after {timeout}s (expected for large targets)")
        return None
    except requests.exceptions.RequestException as e:
        logger.warning(f"REST API request failed: {e}")
        return None

    # Parse JSON
    try:
        data = resp.json()
    except json.JSONDecodeError:
        logger.warning("REST API response was not valid JSON")
        logger.warning(f"  First 300 chars: {resp.text[:300]}")
        return None

    # Parse the response
    records = _parse_rest_response(data)
    if not records:
        logger.warning("No records parsed from REST API response")
        return None

    df = pd.DataFrame(records)
    logger.info(f"REST API returned {len(df)} records")
    return df


def _parse_rest_response(data) -> list[dict]:
    """Parse BindingDB REST API JSON response into flat records."""
    records = []

    # Unwrap nested response structure
    if isinstance(data, dict):
        for key in [
            "getLigandsByUniprotResponse",
            "getLigandsByUniprotsResponse",
            "affinities",
            "result",
            "data",
            "return",
        ]:
            if key in data:
                data = data[key]
                break

    if isinstance(data, dict):
        for key in ["affinities", "affinity", "ligands", "ligand"]:
            if key in data:
                data = data[key]
                break

    if isinstance(data, dict):
        data = [data]

    if not isinstance(data, list):
        logger.warning(f"Unexpected response structure: {type(data)}")
        return records

    for entry in data:
        if not isinstance(entry, dict):
            continue

        record = {}
        # Map various possible field names to standardised names
        field_map = {
            "smiles": ["smiles", "SMILES", "ligand_smiles", "compound_smiles", "query"],
            "monomerid": ["monomerid", "monomerID", "MonomerID", "bdbm", "ligandID"],
            "affinity": ["affinity", "affinityValue", "affinity_value", "value", "IC50", "Ki"],
            "affinity_type": ["affinity_type", "affinityType", "type", "measureType"],
            "source": ["source", "doi", "pmid", "article_doi"],
        }
        for standard_name, candidates in field_map.items():
            for key in candidates:
                if key in entry:
                    record[standard_name] = entry[key]
                    break

        if record:
            records.append(record)

    return records


def download_and_filter_tsv(
    tsv_filename: str,
    search_terms: list[str],
    timeout: int = 300,
) -> pd.DataFrame | None:
    """Download a BindingDB TSV ZIP file and filter for rows matching search terms.

    Parameters
    ----------
    tsv_filename : str
        Name of the ZIP file on BindingDB's download server.
    search_terms : list[str]
        Terms to search for in target-related columns (case-insensitive).
    timeout : int
        Download timeout in seconds.

    Returns
    -------
    pd.DataFrame or None
        Filtered DataFrame with CYP3A4-related rows.
    """
    url = f"{BINDINGDB_DOWNLOAD_BASE}/{tsv_filename}"
    logger.info(f"Downloading {tsv_filename} from BindingDB...")
    logger.info(f"  URL: {url}")

    try:
        resp = requests.get(url, timeout=timeout, stream=True)
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.error(f"Download failed: {e}")
        return None

    # Read into memory
    content = b""
    for chunk in resp.iter_content(chunk_size=131072):
        content += chunk
    logger.info(f"  Downloaded {len(content) / 1024 / 1024:.1f} MB")

    # Verify it's a ZIP
    if content[:2] != b"PK":
        logger.error("Downloaded file is not a valid ZIP archive")
        return None

    # Extract TSV from ZIP
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            tsv_names = [n for n in zf.namelist() if n.endswith(".tsv")]
            if not tsv_names:
                logger.error(f"No TSV file found in ZIP. Contents: {zf.namelist()}")
                return None

            tsv_name = tsv_names[0]
            logger.info(f"  Extracting {tsv_name} from ZIP...")

            with zf.open(tsv_name) as f:
                # Read with low_memory=False to avoid dtype warnings
                df_all = pd.read_csv(f, sep="\t", low_memory=False, on_bad_lines="warn")
    except Exception as e:
        logger.error(f"Failed to extract/parse TSV: {e}")
        return None

    logger.info(f"  Full TSV: {len(df_all)} rows, {len(df_all.columns)} columns")
    logger.info(f"  Columns: {list(df_all.columns[:15])}...")

    # Identify target-related columns to search in
    target_columns = []
    for col in df_all.columns:
        col_lower = col.lower()
        if any(
            term in col_lower
            for term in ["target", "uniprot", "protein", "gene", "organism", "name"]
        ):
            target_columns.append(col)

    if not target_columns:
        # Fallback: search all string columns
        logger.warning("No target-related columns found by name. Searching all string columns.")
        target_columns = [col for col in df_all.columns if df_all[col].dtype == object]

    logger.info(f"  Searching columns: {target_columns}")

    # Filter for CYP3A4
    mask = pd.Series(False, index=df_all.index)
    for col in target_columns:
        col_str = df_all[col].astype(str).str.lower()
        for term in search_terms:
            mask |= col_str.str.contains(term.lower(), na=False)

    df_filtered = df_all[mask].copy()
    logger.info(f"  Filtered to {len(df_filtered)} CYP3A4-related rows")

    if len(df_filtered) == 0:
        # Log which targets exist to help debugging
        for col in target_columns[:3]:
            unique_vals = df_all[col].dropna().unique()
            if len(unique_vals) < 50:
                logger.info(f"  Unique values in {col}: {list(unique_vals[:20])}")
            else:
                # Check if any CYP terms appear
                cyp_matches = [v for v in unique_vals if "cyp" in str(v).lower() or "p450" in str(v).lower()]
                logger.info(f"  CYP/P450 matches in {col} ({len(unique_vals)} unique): {cyp_matches[:20]}")

    return df_filtered if len(df_filtered) > 0 else None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("Downloading CYP3A4 binding data from BindingDB")
    logger.info(f"  CYP3A4 UniProt ID: {CYP3A4_UNIPROT}")
    logger.info("=" * 70)

    start_time = time.time()
    max_time = 5 * 60  # 5-minute budget

    df = None

    # ------------------------------------------------------------------
    # Attempt 1: REST API (fastest if it works, but often times out
    # for popular targets with many ligands)
    # ------------------------------------------------------------------
    logger.info("\n--- Attempt 1: BindingDB REST API ---")
    df = attempt_rest_api(CYP3A4_UNIPROT, cutoff_nm=10000, timeout=90)

    elapsed = time.time() - start_time
    if df is not None and len(df) > 0:
        logger.info(f"REST API succeeded ({elapsed:.0f}s)")
    else:
        logger.info(f"REST API did not return data ({elapsed:.0f}s). Falling back to TSV download.")

    # ------------------------------------------------------------------
    # Attempt 2: Download BindingDB TSV subset and filter locally
    # ------------------------------------------------------------------
    if (df is None or len(df) == 0) and (time.time() - start_time) < max_time:
        for tsv_file in BINDINGDB_TSV_SUBSETS:
            logger.info(f"\n--- Attempt 2: Download & filter {tsv_file} ---")
            df = download_and_filter_tsv(
                tsv_file,
                search_terms=CYP3A4_SEARCH_TERMS,
                timeout=300,
            )
            elapsed = time.time() - start_time
            if df is not None and len(df) > 0:
                logger.info(f"TSV download + filter succeeded ({elapsed:.0f}s)")
                break
            else:
                logger.warning(f"No CYP3A4 data found in {tsv_file} ({elapsed:.0f}s)")

            if elapsed > max_time:
                logger.warning("Time budget exceeded, stopping.")
                break

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    if df is not None and len(df) > 0:
        output_file = OUTPUT_DIR / "bindingdb_cyp3a4.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"\nSaved {len(df)} records to {output_file}")
        logger.info(f"Columns: {list(df.columns)}")

        # Summary statistics
        _log_summary(df)
    else:
        elapsed = time.time() - start_time
        logger.warning(f"\nAll BindingDB download attempts failed ({elapsed:.0f}s).")
        logger.warning(
            "BindingDB REST API timed out (504) for CYP3A4, which is a popular target "
            "with many ligands. The TSV subset download was also attempted.\n"
            "\n"
            "Attempted endpoints:\n"
            "  1. REST API: GET /rest/getLigandsByUniprot?uniprot=P08684;10000 (504 timeout)\n"
            "  2. TSV download + local filter: BindingDB_BindingDB_Articles TSV\n"
            "\n"
            "For manual download, visit:\n"
            "  https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp\n"
            "  Download BindingDB_All_*_tsv.zip and filter for UniProt P08684\n"
            "\n"
            "Existing CYP3A4 data sources already in this project:\n"
            "  - data/raw/chembl_cyp3a4_inhibition.csv (ChEMBL)\n"
            "  - data/raw/tdc_cyp3a4_veith_proper.csv (TDC Veith dataset)\n"
            "  - data/raw/pubchem_cyp3a4.csv (PubChem)"
        )

    total_time = time.time() - start_time
    logger.info(f"\nTotal elapsed time: {total_time:.1f}s")


def _log_summary(df: pd.DataFrame):
    """Log summary statistics for the downloaded data."""
    # Look for SMILES column
    smiles_col = None
    for candidate in ["Ligand SMILES", "SMILES", "smiles", "CanonicalSmiles"]:
        if candidate in df.columns:
            smiles_col = candidate
            break

    if smiles_col:
        n_smiles = df[smiles_col].notna().sum()
        n_unique = df[smiles_col].nunique()
        logger.info(f"SMILES ('{smiles_col}'): {n_smiles} present, {n_unique} unique")

    # Look for affinity columns (BindingDB TSV has multiple: IC50, Ki, Kd, EC50)
    aff_cols = [c for c in df.columns if any(term in c for term in ["IC50", "Ki", "Kd", "EC50"])]
    for col in aff_cols[:4]:
        non_null = df[col].notna().sum()
        if non_null > 0:
            logger.info(f"  {col}: {non_null} values")

    # Look for target name column
    for candidate in ["Target Name", "BindingDB Target Chain Sequence"]:
        if candidate in df.columns:
            logger.info(f"  Target names: {df[candidate].nunique()} unique")
            break


if __name__ == "__main__":
    main()
