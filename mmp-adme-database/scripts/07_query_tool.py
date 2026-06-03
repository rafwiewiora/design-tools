#!/usr/bin/env python
"""
MMP Query Tool - Look up matched molecular pair transformations for a query molecule.

Given a SMILES string, searches all MMP analysis databases to find:
- Known MMPs involving the query molecule (exact or substructure match)
- Applicable transformations and their predicted ADME effects
- Cross-endpoint summary of recommended modifications

Usage:
    python 07_query_tool.py "c1ccc(Cl)cc1"
    python 07_query_tool.py "c1ccc(Cl)cc1" --mode substructure
    python 07_query_tool.py "c1ccc(Cl)cc1" --csv results.csv
    python 07_query_tool.py "c1ccc(Cl)cc1" --min-pairs 5 --top 20
"""

import argparse
import csv
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

# Suppress RDKit warnings for cleaner output
RDLogger.DisableLog("rdApp.*")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

MMP_DIR = Path(__file__).parent.parent / "data" / "mmp_databases"

# ---------------------------------------------------------------------------
# Endpoint metadata: human-readable names, property interpretation, and
# which direction of delta is "beneficial" for drug design.
# ---------------------------------------------------------------------------
ENDPOINT_META = {
    "cyp3a4_binary": {
        "label": "CYP3A4 Inhibition (binary)",
        "unit": "class (0/1)",
        "beneficial_direction": "negative",  # negative delta = less inhibition
        "interpret_pos": "increases CYP3A4 inhibition risk",
        "interpret_neg": "reduces CYP3A4 inhibition risk",
    },
    "cyp3a4_pic50": {
        "label": "CYP3A4 Inhibition (pIC50)",
        "unit": "pIC50",
        "beneficial_direction": "negative",
        "interpret_pos": "increases CYP3A4 inhibition potency",
        "interpret_neg": "reduces CYP3A4 inhibition potency",
    },
    "microsomal_clint": {
        "label": "Microsomal Stability (log CLint)",
        "unit": "log CLint",
        "beneficial_direction": "negative",  # lower clearance = more stable
        "interpret_pos": "decreases microsomal stability (higher clearance)",
        "interpret_neg": "improves microsomal stability (lower clearance)",
    },
    "microsomal_t12": {
        "label": "Microsomal Half-life (log t1/2)",
        "unit": "log t1/2",
        "beneficial_direction": "positive",  # longer half-life = more stable
        "interpret_pos": "improves microsomal half-life",
        "interpret_neg": "decreases microsomal half-life",
    },
    "microsomal_human_binary": {
        "label": "Human Microsomal Stability (binary)",
        "unit": "class (0/1)",
        "beneficial_direction": "positive",  # 1 = stable
        "interpret_pos": "improves human microsomal stability",
        "interpret_neg": "decreases human microsomal stability",
    },
    "hepatocyte_clint": {
        "label": "Hepatocyte Stability (log CLint)",
        "unit": "log CLint",
        "beneficial_direction": "negative",
        "interpret_pos": "decreases hepatocyte stability (higher clearance)",
        "interpret_neg": "improves hepatocyte stability (lower clearance)",
    },
}


def canonicalize(smiles: str) -> str | None:
    """Return canonical SMILES or None if invalid."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def discover_databases() -> dict[str, Path]:
    """Find all *_analysis.db files and return {endpoint_name: path}."""
    dbs = {}
    for db_path in sorted(MMP_DIR.glob("*_analysis.db")):
        name = db_path.stem.replace("_analysis", "")
        dbs[name] = db_path
    return dbs


# ---------------------------------------------------------------------------
# Search functions
# ---------------------------------------------------------------------------

def search_exact(db_path: Path, query_smi: str) -> pd.DataFrame:
    """Find pairs where the query molecule appears as smiles_1 or smiles_2 (exact canonical match)."""
    conn = sqlite3.connect(str(db_path))
    query = """
        SELECT smiles_1, smiles_2, mol_id_1, mol_id_2,
               core, constant_part, variable_1, variable_2,
               value_1, value_2, delta, transform
        FROM pairs
        WHERE smiles_1 = ? OR smiles_2 = ?
    """
    df = pd.read_sql_query(query, conn, params=(query_smi, query_smi))
    conn.close()
    return df


def search_substructure(db_path: Path, query_mol: Chem.Mol) -> pd.DataFrame:
    """Find pairs where the query is a substructure of smiles_1 or smiles_2.

    Because the databases can be large, we first pull all distinct SMILES and
    filter in Python using RDKit substructure matching, then retrieve matching
    pairs.
    """
    conn = sqlite3.connect(str(db_path))

    # Collect unique SMILES from both columns
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT smiles_1 FROM pairs")
    smiles_set = {row[0] for row in cursor.fetchall()}
    cursor.execute("SELECT DISTINCT smiles_2 FROM pairs")
    smiles_set.update(row[0] for row in cursor.fetchall())

    # Substructure filter
    matching_smiles = set()
    for smi in smiles_set:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and mol.HasSubstructMatch(query_mol):
            matching_smiles.add(smi)

    if not matching_smiles:
        conn.close()
        return pd.DataFrame()

    # Build parameterised query
    placeholders = ",".join(["?"] * len(matching_smiles))
    smiles_list = list(matching_smiles)
    query = f"""
        SELECT smiles_1, smiles_2, mol_id_1, mol_id_2,
               core, constant_part, variable_1, variable_2,
               value_1, value_2, delta, transform
        FROM pairs
        WHERE smiles_1 IN ({placeholders}) OR smiles_2 IN ({placeholders})
    """
    df = pd.read_sql_query(query, conn, params=smiles_list + smiles_list)
    conn.close()
    return df


def get_transform_stats(db_path: Path, transforms: list[str]) -> pd.DataFrame:
    """Retrieve aggregated statistics for a list of transforms."""
    if not transforms:
        return pd.DataFrame()
    conn = sqlite3.connect(str(db_path))
    placeholders = ",".join(["?"] * len(transforms))
    query = f"""
        SELECT transform, num_pairs, mean_delta, median_delta, std_delta,
               min_delta, max_delta, category
        FROM transforms
        WHERE transform IN ({placeholders})
    """
    df = pd.read_sql_query(query, conn, params=transforms)
    conn.close()
    return df


# ---------------------------------------------------------------------------
# Orientation: make sure the query molecule is always "molecule 1"
# ---------------------------------------------------------------------------

def orient_pairs(pairs_df: pd.DataFrame, query_smi: str, mode: str,
                 query_mol: Chem.Mol | None = None) -> pd.DataFrame:
    """Reorient pairs so the query molecule is always on the 'from' side.

    For exact mode, we flip rows where query matches smiles_2.
    For substructure mode, we flip rows where the query is a substructure of
    smiles_2 but NOT of smiles_1 (prefer keeping original orientation when both
    match).
    """
    if pairs_df.empty:
        return pairs_df

    df = pairs_df.copy()

    if mode == "exact":
        needs_flip = df["smiles_1"] != query_smi
    else:
        # Substructure: check which side(s) match
        def _has_substruct(smi: str) -> bool:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or query_mol is None:
                return False
            return mol.HasSubstructMatch(query_mol)

        s1_match = df["smiles_1"].map(_has_substruct)
        s2_match = df["smiles_2"].map(_has_substruct)
        # Flip only when smiles_2 matches but smiles_1 does not
        needs_flip = ~s1_match & s2_match

    # Swap columns for rows that need flipping
    flip_idx = df.index[needs_flip]
    for col_a, col_b in [
        ("smiles_1", "smiles_2"),
        ("mol_id_1", "mol_id_2"),
        ("variable_1", "variable_2"),
        ("value_1", "value_2"),
    ]:
        df.loc[flip_idx, [col_a, col_b]] = df.loc[flip_idx, [col_b, col_a]].values

    # Invert delta and reverse transform direction for flipped rows
    df.loc[flip_idx, "delta"] = -df.loc[flip_idx, "delta"]
    df.loc[flip_idx, "transform"] = df.loc[flip_idx, "transform"].apply(
        lambda t: ">>".join(t.split(">>")[::-1]) if ">>" in t else t
    )

    return df


# ---------------------------------------------------------------------------
# Interpretation helpers
# ---------------------------------------------------------------------------

def interpret_delta(endpoint: str, mean_delta: float) -> str:
    """Return a human-readable interpretation of the mean delta."""
    meta = ENDPOINT_META.get(endpoint, {})
    if mean_delta > 0.01:
        return meta.get("interpret_pos", "increases property value")
    elif mean_delta < -0.01:
        return meta.get("interpret_neg", "decreases property value")
    return "negligible effect"


def is_beneficial(endpoint: str, mean_delta: float) -> bool | None:
    """Return True if the delta is in the beneficial direction, False if not, None if neutral."""
    meta = ENDPOINT_META.get(endpoint, {})
    direction = meta.get("beneficial_direction", "negative")
    if abs(mean_delta) < 0.01:
        return None
    if direction == "negative":
        return mean_delta < 0
    return mean_delta > 0


# ---------------------------------------------------------------------------
# Main search orchestration
# ---------------------------------------------------------------------------

def run_query(query_smi: str, mode: str = "exact", min_pairs: int = 3,
              top_n: int = 25) -> dict[str, pd.DataFrame]:
    """Run the MMP query across all endpoints and return results.

    Returns a dict mapping endpoint name -> DataFrame of oriented pair results.
    """
    query_can = canonicalize(query_smi)
    if query_can is None:
        logger.error("Invalid SMILES: %s", query_smi)
        sys.exit(1)

    query_mol = Chem.MolFromSmiles(query_can)
    databases = discover_databases()

    if not databases:
        logger.error("No analysis databases found in %s", MMP_DIR)
        sys.exit(1)

    logger.info("Query molecule: %s (canonical: %s)", query_smi, query_can)
    logger.info("Search mode: %s", mode)
    logger.info("Found %d endpoint databases", len(databases))

    results: dict[str, pd.DataFrame] = {}

    for endpoint, db_path in databases.items():
        logger.info("  Searching %s ...", endpoint)
        if mode == "exact":
            pairs = search_exact(db_path, query_can)
        else:
            pairs = search_substructure(db_path, query_mol)

        if pairs.empty:
            logger.info("    -> 0 pairs found")
            continue

        pairs = orient_pairs(pairs, query_can, mode, query_mol)
        logger.info("    -> %d pairs found", len(pairs))
        results[endpoint] = pairs

    return results


def aggregate_transforms(results: dict[str, pd.DataFrame],
                         min_pairs: int = 3,
                         top_n: int = 25) -> pd.DataFrame:
    """Aggregate pair-level results into a summary of transforms across endpoints.

    Returns a single DataFrame with one row per (transform, endpoint).
    """
    rows = []

    for endpoint, pairs_df in results.items():
        if pairs_df.empty:
            continue

        grouped = pairs_df.groupby("transform").agg(
            num_pairs=("delta", "size"),
            mean_delta=("delta", "mean"),
            median_delta=("delta", "median"),
            std_delta=("delta", "std"),
            example_from=("smiles_1", "first"),
            example_to=("smiles_2", "first"),
        ).reset_index()

        grouped = grouped[grouped["num_pairs"] >= min_pairs]
        if grouped.empty:
            continue

        grouped["endpoint"] = endpoint
        meta = ENDPOINT_META.get(endpoint, {})
        grouped["endpoint_label"] = meta.get("label", endpoint)
        grouped["interpretation"] = grouped["mean_delta"].apply(
            lambda d: interpret_delta(endpoint, d)
        )
        grouped["beneficial"] = grouped["mean_delta"].apply(
            lambda d: is_beneficial(endpoint, d)
        )

        rows.append(grouped)

    if not rows:
        return pd.DataFrame()

    combined = pd.concat(rows, ignore_index=True)
    combined["std_delta"] = combined["std_delta"].fillna(0.0)
    # Confidence score: more pairs + lower std = higher confidence
    combined["confidence"] = combined["num_pairs"] / (1 + combined["std_delta"])
    combined = combined.sort_values("confidence", ascending=False)

    return combined.head(top_n * len(results))  # allow top_n per endpoint


def build_cross_endpoint_summary(agg: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    """Pivot the aggregated table so each transform shows its effect across endpoints."""
    if agg.empty:
        return pd.DataFrame()

    # Rank transforms by total confidence across endpoints
    transform_rank = (
        agg.groupby("transform")["confidence"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
    )
    top_transforms = transform_rank.index.tolist()

    rows = []
    for t in top_transforms:
        subset = agg[agg["transform"] == t]
        row = {"transform": t}
        total_pairs = 0
        total_confidence = 0.0
        beneficial_count = 0
        detrimental_count = 0

        for _, r in subset.iterrows():
            ep = r["endpoint"]
            row[f"{ep}_delta"] = round(r["mean_delta"], 4)
            row[f"{ep}_pairs"] = int(r["num_pairs"])
            row[f"{ep}_interp"] = r["interpretation"]
            total_pairs += r["num_pairs"]
            total_confidence += r["confidence"]
            if r["beneficial"] is True:
                beneficial_count += 1
            elif r["beneficial"] is False:
                detrimental_count += 1

        row["total_pairs"] = total_pairs
        row["total_confidence"] = round(total_confidence, 2)
        row["endpoints_beneficial"] = beneficial_count
        row["endpoints_detrimental"] = detrimental_count
        row["num_endpoints"] = len(subset)
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values("total_confidence", ascending=False).reset_index(drop=True)
    return summary


# ---------------------------------------------------------------------------
# Display functions
# ---------------------------------------------------------------------------

def format_transform_short(transform: str, max_len: int = 50) -> str:
    """Shorten a transform SMARTS for display."""
    if len(transform) <= max_len:
        return transform
    parts = transform.split(">>")
    if len(parts) == 2:
        half = max_len // 2 - 2
        return f"{parts[0][:half]}..>>{parts[1][:half]}.."
    return transform[:max_len] + "..."


def print_pair_details(results: dict[str, pd.DataFrame], max_per_endpoint: int = 10):
    """Print detailed pair-level results."""
    for endpoint, pairs_df in results.items():
        meta = ENDPOINT_META.get(endpoint, {})
        label = meta.get("label", endpoint)
        print(f"\n{'=' * 80}")
        print(f"  {label}")
        print(f"  {len(pairs_df)} pairs found")
        print(f"{'=' * 80}")

        show = pairs_df.head(max_per_endpoint)
        for _, row in show.iterrows():
            delta_str = f"{row['delta']:+.4f}" if pd.notna(row["delta"]) else "N/A"
            interp = interpret_delta(endpoint, row["delta"]) if pd.notna(row["delta"]) else ""
            print(f"\n  {row['smiles_1']}")
            print(f"    -> {row['smiles_2']}")
            print(f"    Transform : {format_transform_short(row['transform'], 60)}")
            print(f"    Fragment  : {row['variable_1']}  ->  {row['variable_2']}")
            print(f"    Delta     : {delta_str}  ({interp})")

        if len(pairs_df) > max_per_endpoint:
            print(f"\n  ... and {len(pairs_df) - max_per_endpoint} more pairs")


def print_transform_summary(agg: pd.DataFrame, top_n: int = 25):
    """Print the aggregated transform summary table."""
    if agg.empty:
        print("\nNo transforms found meeting the minimum pair threshold.")
        return

    print(f"\n{'=' * 90}")
    print("  TRANSFORM SUMMARY (ranked by confidence)")
    print(f"{'=' * 90}")
    print(f"  {'Transform':<50s} {'Endpoint':<22s} {'Delta':>8s} {'Pairs':>6s} {'Conf':>7s}  Interpretation")
    print(f"  {'-' * 50} {'-' * 22} {'-' * 8} {'-' * 6} {'-' * 7}  {'-' * 30}")

    shown = 0
    for _, row in agg.iterrows():
        if shown >= top_n:
            break
        t_short = format_transform_short(row["transform"], 48)
        ben = ""
        if row["beneficial"] is True:
            ben = " [+]"
        elif row["beneficial"] is False:
            ben = " [-]"
        print(
            f"  {t_short:<50s} {row['endpoint_label']:<22s} "
            f"{row['mean_delta']:>+8.4f} {int(row['num_pairs']):>6d} "
            f"{row['confidence']:>7.1f}  {row['interpretation']}{ben}"
        )
        shown += 1


def print_cross_endpoint_summary(summary: pd.DataFrame):
    """Print the cross-endpoint pivot summary."""
    if summary.empty:
        print("\nNo cross-endpoint transforms found.")
        return

    # Identify all endpoints that appear in the columns
    all_endpoints = sorted(
        {col.replace("_delta", "") for col in summary.columns if col.endswith("_delta")}
    )

    print(f"\n{'=' * 90}")
    print("  CROSS-ENDPOINT RECOMMENDATION TABLE")
    print(f"{'=' * 90}")

    # Header
    header_parts = [f"  {'Transform':<45s}"]
    for ep in all_endpoints:
        meta = ENDPOINT_META.get(ep, {})
        short_label = meta.get("label", ep).split("(")[0].strip()[:18]
        header_parts.append(f"{short_label:>18s}")
    header_parts.append(f"{'Pairs':>7s}")
    header_parts.append(f"{'Score':>7s}")
    header_parts.append(f"{'Ben/Det':>8s}")
    print("".join(header_parts))
    print(f"  {'-' * (len(''.join(header_parts)) - 2)}")

    for _, row in summary.iterrows():
        t_short = format_transform_short(row["transform"], 43)
        parts = [f"  {t_short:<45s}"]
        for ep in all_endpoints:
            delta_col = f"{ep}_delta"
            if delta_col in row and pd.notna(row.get(delta_col)):
                pairs_col = f"{ep}_pairs"
                n = int(row.get(pairs_col, 0))
                d = row[delta_col]
                marker = ""
                ben = is_beneficial(ep, d)
                if ben is True:
                    marker = "+"
                elif ben is False:
                    marker = "-"
                parts.append(f"{d:>+7.3f}{marker} n={n:<4d}")
            else:
                parts.append(f"{'---':>18s}")
        parts.append(f"{int(row['total_pairs']):>7d}")
        parts.append(f"{row['total_confidence']:>7.1f}")
        nb = int(row.get("endpoints_beneficial", 0))
        nd = int(row.get("endpoints_detrimental", 0))
        parts.append(f"  {nb}+ / {nd}-")
        print("".join(parts))

    print()
    print("  Legend: [+] beneficial direction, [-] detrimental direction")
    print("  Confidence = num_pairs / (1 + std_delta), summed across endpoints")


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def export_csv(agg: pd.DataFrame, summary: pd.DataFrame, output_path: str):
    """Export results to CSV files."""
    base = Path(output_path)

    # Detailed per-endpoint transforms
    detail_path = base.with_suffix(".detail.csv") if not str(base).endswith(".detail.csv") else base
    if not agg.empty:
        export_cols = [
            "transform", "endpoint", "endpoint_label", "num_pairs",
            "mean_delta", "median_delta", "std_delta", "confidence",
            "interpretation", "beneficial", "example_from", "example_to",
        ]
        existing_cols = [c for c in export_cols if c in agg.columns]
        agg[existing_cols].to_csv(str(detail_path), index=False)
        logger.info("Exported detailed results to %s", detail_path)

    # Cross-endpoint summary
    summary_path = base.with_suffix(".summary.csv") if not str(base).endswith(".summary.csv") else base
    if not summary.empty:
        summary.to_csv(str(summary_path), index=False)
        logger.info("Exported cross-endpoint summary to %s", summary_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MMP Query Tool: look up matched molecular pair transformations for a query molecule.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s "c1ccc(Cl)cc1"
  %(prog)s "c1ccc(Cl)cc1" --mode substructure --min-pairs 3
  %(prog)s "CC(=O)Oc1ccccc1C(O)=O" --csv aspirin_results.csv
  %(prog)s "c1ccccc1" --top 30 --details
        """,
    )
    parser.add_argument(
        "smiles",
        help="Query molecule SMILES string",
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["exact", "substructure"],
        default="exact",
        help="Search mode: 'exact' matches canonical SMILES, "
             "'substructure' finds molecules containing the query as a substructure "
             "(default: exact)",
    )
    parser.add_argument(
        "--min-pairs", "-n",
        type=int,
        default=2,
        help="Minimum number of pairs for a transform to be reported (default: 2)",
    )
    parser.add_argument(
        "--top", "-t",
        type=int,
        default=25,
        help="Maximum number of transforms to show per endpoint (default: 25)",
    )
    parser.add_argument(
        "--csv", "-o",
        type=str,
        default=None,
        help="Export results to CSV file(s). Creates <name>.detail.csv and <name>.summary.csv",
    )
    parser.add_argument(
        "--details", "-d",
        action="store_true",
        help="Show detailed pair-level information",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress logging (only show results)",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.quiet:
        logging.getLogger().setLevel(logging.WARNING)

    # Validate SMILES
    query_can = canonicalize(args.smiles)
    if query_can is None:
        print(f"Error: Invalid SMILES string: {args.smiles}", file=sys.stderr)
        sys.exit(1)

    print(f"\nMMP Query Tool")
    print(f"Query  : {args.smiles}")
    print(f"Canon  : {query_can}")
    print(f"Mode   : {args.mode}")
    print(f"Min pairs: {args.min_pairs}")

    # Run the search
    results = run_query(args.smiles, mode=args.mode, min_pairs=args.min_pairs,
                        top_n=args.top)

    if not results:
        print("\nNo matched molecular pairs found for this molecule in any endpoint database.")
        print("Suggestions:")
        print("  - Try --mode substructure for a broader search")
        print("  - The query molecule may not be present in the underlying datasets")
        sys.exit(0)

    # Pair-level details
    if args.details:
        print_pair_details(results)

    # Aggregate transforms
    agg = aggregate_transforms(results, min_pairs=args.min_pairs, top_n=args.top)
    print_transform_summary(agg, top_n=args.top)

    # Cross-endpoint summary
    summary = build_cross_endpoint_summary(agg, top_n=args.top)
    print_cross_endpoint_summary(summary)

    # CSV export
    if args.csv:
        export_csv(agg, summary, args.csv)

    # Final count
    total_pairs = sum(len(df) for df in results.values())
    print(f"\nTotal: {total_pairs} pairs across {len(results)} endpoints")


if __name__ == "__main__":
    main()
