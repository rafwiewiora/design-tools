#!/usr/bin/env python
"""
Analyze MMP transformations and generate visualizations.

Produces:
- Bar charts of most common transformations
- Property change distributions
- Heatmaps of transform effects across endpoints
- Summary tables
"""

import os
import logging
import sqlite3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Draw, AllChem

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MMP_DIR = Path(__file__).parent.parent / "data" / "mmp_databases"
ANALYSIS_DIR = Path(__file__).parent.parent / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def load_transforms(name):
    """Load transform statistics from CSV."""
    path = MMP_DIR / f"{name}_transforms.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def load_pairs(name):
    """Load pair data from CSV."""
    path = MMP_DIR / f"{name}_pairs.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def format_transform(transform_str, max_len=30):
    """Format a SMARTS transform for display."""
    if len(transform_str) > max_len:
        parts = transform_str.split('>>')
        if len(parts) == 2:
            p1 = parts[0][:max_len//2-2]
            p2 = parts[1][:max_len//2-2]
            return f"{p1}..>>{p2}.."
        return transform_str[:max_len] + "..."
    return transform_str


def plot_top_transforms(transforms_df, name, title, n_top=20):
    """Plot the most frequent transformations."""
    if len(transforms_df) == 0:
        return

    top = transforms_df.head(n_top).copy()
    top['transform_short'] = top['transform'].apply(lambda x: format_transform(x, 40))

    fig, axes = plt.subplots(1, 2, figsize=(18, max(8, n_top * 0.4)))

    # Frequency plot
    ax = axes[0]
    bars = ax.barh(range(len(top)), top['num_pairs'], color='steelblue', alpha=0.8)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top['transform_short'], fontsize=8, fontfamily='monospace')
    ax.set_xlabel('Number of Pairs')
    ax.set_title(f'Most Frequent Transforms\n{title}')
    ax.invert_yaxis()

    # Mean delta plot
    ax = axes[1]
    colors = ['green' if d > 0 else 'red' for d in top['mean_delta']]
    ax.barh(range(len(top)), top['mean_delta'], color=colors, alpha=0.7)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top['transform_short'], fontsize=8, fontfamily='monospace')
    ax.set_xlabel('Mean Property Change (delta)')
    ax.set_title(f'Mean Property Change\n{title}')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(ANALYSIS_DIR / f"{name}_top_transforms.png", dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"  Saved {name}_top_transforms.png")


def plot_delta_distribution(pairs_df, name, title, property_label='Delta'):
    """Plot the distribution of property changes across all pairs."""
    if len(pairs_df) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram of deltas
    ax = axes[0]
    ax.hist(pairs_df['delta'].dropna(), bins=50, color='steelblue', alpha=0.7, edgecolor='white')
    ax.axvline(x=0, color='red', linestyle='--', linewidth=1)
    ax.set_xlabel(property_label)
    ax.set_ylabel('Count')
    ax.set_title(f'Distribution of Property Changes\n{title}')
    mean_delta = pairs_df['delta'].mean()
    ax.axvline(x=mean_delta, color='orange', linestyle='--', linewidth=1, label=f'Mean: {mean_delta:.3f}')
    ax.legend()

    # Box plot by transform category (if available)
    ax = axes[1]
    if 'transform' in pairs_df.columns:
        # Get top 10 transforms by frequency
        top_transforms = pairs_df['transform'].value_counts().head(10).index
        subset = pairs_df[pairs_df['transform'].isin(top_transforms)].copy()
        subset['transform_short'] = subset['transform'].apply(lambda x: format_transform(x, 25))

        if len(subset) > 0:
            order = subset.groupby('transform_short')['delta'].median().sort_values().index
            sns.boxplot(data=subset, y='transform_short', x='delta', order=order, ax=ax,
                       hue='transform_short', legend=False, fliersize=2, palette='RdYlGn')
            ax.axvline(x=0, color='red', linestyle='--', linewidth=0.5)
            ax.set_xlabel(property_label)
            ax.set_ylabel('')
            ax.set_title(f'Property Changes by Transform\n(Top 10 by frequency)')

    plt.tight_layout()
    plt.savefig(ANALYSIS_DIR / f"{name}_delta_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"  Saved {name}_delta_distribution.png")


def plot_impactful_transforms(transforms_df, name, title, n_top=15, min_pairs=5):
    """Plot most impactful transforms (largest absolute mean delta with min support)."""
    if len(transforms_df) == 0:
        return

    # Filter by minimum support
    supported = transforms_df[transforms_df['num_pairs'] >= min_pairs].copy()
    if len(supported) == 0:
        supported = transforms_df[transforms_df['num_pairs'] >= 3].copy()

    if len(supported) == 0:
        return

    supported['abs_mean_delta'] = supported['mean_delta'].abs()
    top_impact = supported.nlargest(n_top, 'abs_mean_delta')
    top_impact['transform_short'] = top_impact['transform'].apply(lambda x: format_transform(x, 40))

    fig, ax = plt.subplots(figsize=(12, max(6, n_top * 0.4)))

    colors = ['green' if d > 0 else 'red' for d in top_impact['mean_delta']]
    bars = ax.barh(range(len(top_impact)), top_impact['mean_delta'], color=colors, alpha=0.7)

    # Add pair count labels
    for i, (_, row) in enumerate(top_impact.iterrows()):
        ax.text(row['mean_delta'] + (0.02 if row['mean_delta'] >= 0 else -0.02),
                i, f"n={int(row['num_pairs'])}",
                va='center', ha='left' if row['mean_delta'] >= 0 else 'right',
                fontsize=8, color='gray')

    ax.set_yticks(range(len(top_impact)))
    ax.set_yticklabels(top_impact['transform_short'], fontsize=8, fontfamily='monospace')
    ax.set_xlabel('Mean Property Change')
    ax.set_title(f'Most Impactful Transforms (min {min_pairs} pairs)\n{title}')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(ANALYSIS_DIR / f"{name}_impactful_transforms.png", dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"  Saved {name}_impactful_transforms.png")


def generate_summary_table(transforms_df, name, title, n_top=30, min_pairs=3):
    """Generate a summary table of key transformations."""
    if len(transforms_df) == 0:
        return

    supported = transforms_df[transforms_df['num_pairs'] >= min_pairs].copy()
    if len(supported) == 0:
        return

    # Sort by absolute mean delta
    supported['abs_mean_delta'] = supported['mean_delta'].abs()
    top = supported.nlargest(n_top, 'abs_mean_delta')

    # Format table
    summary = top[['transform', 'num_pairs', 'mean_delta', 'median_delta', 'std_delta']].copy()
    summary.columns = ['Transformation', 'Pairs', 'Mean Delta', 'Median Delta', 'Std Delta']

    for col in ['Mean Delta', 'Median Delta', 'Std Delta']:
        summary[col] = summary[col].round(3)

    summary['Direction'] = summary['Mean Delta'].apply(
        lambda x: 'Increase' if x > 0 else ('Decrease' if x < 0 else 'Neutral')
    )

    output_file = ANALYSIS_DIR / f"{name}_summary_table.csv"
    summary.to_csv(output_file, index=False)
    logger.info(f"  Saved summary table: {output_file}")

    return summary


def cross_endpoint_analysis():
    """Analyze transformations across multiple ADME endpoints."""
    logger.info("=== Cross-endpoint analysis ===")

    endpoint_data = {}
    endpoint_names = {
        'cyp3a4_pic50': 'CYP3A4 pIC50',
        'cyp3a4_binary': 'CYP3A4 Binary',
        'cyp1a2_binary': 'CYP1A2 Binary',
        'cyp2c9_binary': 'CYP2C9 Binary',
        'cyp2c19_binary': 'CYP2C19 Binary',
        'cyp2d6_binary': 'CYP2D6 Binary',
        'microsomal_clint': 'Microsomal CLint',
        'microsomal_t12': 'Microsomal t1/2',
        'microsomal_human_binary': 'HLM Binary',
        'hepatocyte_clint': 'Hepatocyte CLint',
    }

    for key, label in endpoint_names.items():
        transforms = load_transforms(key)
        if len(transforms) > 0:
            endpoint_data[label] = transforms
            logger.info(f"  Loaded {len(transforms)} transforms for {label}")

    if len(endpoint_data) < 2:
        logger.info("  Not enough endpoints for cross-analysis")
        return

    # Find common transformations across endpoints
    all_transforms = set()
    for label, df in endpoint_data.items():
        all_transforms.update(df['transform'].unique())

    # Build matrix of mean deltas
    transform_list = sorted(all_transforms)
    matrix_data = {}

    for label, df in endpoint_data.items():
        transform_to_delta = dict(zip(df['transform'], df['mean_delta']))
        transform_to_count = dict(zip(df['transform'], df['num_pairs']))
        matrix_data[label] = {
            'delta': [transform_to_delta.get(t, np.nan) for t in transform_list],
            'count': [transform_to_count.get(t, 0) for t in transform_list],
        }

    # Create a cross-endpoint comparison for transforms appearing in >= 2 endpoints
    multi_endpoint = []
    for i, t in enumerate(transform_list):
        endpoints_with_data = 0
        row = {'transform': t}
        for label in endpoint_data:
            delta = matrix_data[label]['delta'][i]
            count = matrix_data[label]['count'][i]
            if not np.isnan(delta) and count >= 3:
                endpoints_with_data += 1
                row[f'{label}_delta'] = delta
                row[f'{label}_pairs'] = count

        if endpoints_with_data >= 2:
            row['num_endpoints'] = endpoints_with_data
            multi_endpoint.append(row)

    if multi_endpoint:
        multi_df = pd.DataFrame(multi_endpoint)
        multi_df = multi_df.sort_values('num_endpoints', ascending=False)
        multi_df.to_csv(ANALYSIS_DIR / "cross_endpoint_transforms.csv", index=False)
        logger.info(f"  Found {len(multi_df)} transforms appearing in >= 2 endpoints")

        # Heatmap
        delta_cols = [c for c in multi_df.columns if '_delta' in c]
        if len(delta_cols) >= 2 and len(multi_df) >= 5:
            top_multi = multi_df.head(30)
            heatmap_data = top_multi[delta_cols].copy()
            heatmap_data.index = top_multi['transform'].apply(lambda x: format_transform(x, 30))
            heatmap_data.columns = [c.replace('_delta', '') for c in delta_cols]

            fig, ax = plt.subplots(figsize=(max(10, len(delta_cols) * 2.5), max(8, len(top_multi) * 0.4)))
            sns.heatmap(heatmap_data.astype(float), cmap='RdYlGn', center=0, annot=True, fmt='.2f',
                       ax=ax, xticklabels=True, yticklabels=True, linewidths=0.5)
            ax.set_title('Cross-Endpoint Transform Effects\n(Mean property change, min 3 pairs per endpoint)')
            plt.tight_layout()
            plt.savefig(ANALYSIS_DIR / "cross_endpoint_heatmap.png", dpi=150, bbox_inches='tight')
            plt.close()
            logger.info("  Saved cross_endpoint_heatmap.png")


def generate_overview_stats():
    """Generate overview statistics for all databases."""
    logger.info("=== Generating overview statistics ===")

    stats = []

    for db_file in sorted(MMP_DIR.glob("*_transforms.csv")):
        name = db_file.stem.replace('_transforms', '')
        transforms = pd.read_csv(db_file)
        pairs_file = MMP_DIR / f"{name}_pairs.csv"

        if pairs_file.exists():
            pairs = pd.read_csv(pairs_file)
            n_molecules = len(set(pairs['smiles_1'].unique()) | set(pairs['smiles_2'].unique()))
        else:
            pairs = pd.DataFrame()
            n_molecules = 0

        stats.append({
            'Endpoint': name,
            'Total Pairs': len(pairs),
            'Unique Transforms': len(transforms),
            'Unique Molecules': n_molecules,
            'Transforms (>=3 pairs)': len(transforms[transforms['num_pairs'] >= 3]) if len(transforms) > 0 else 0,
            'Transforms (>=5 pairs)': len(transforms[transforms['num_pairs'] >= 5]) if len(transforms) > 0 else 0,
            'Transforms (>=10 pairs)': len(transforms[transforms['num_pairs'] >= 10]) if len(transforms) > 0 else 0,
        })

    if stats:
        stats_df = pd.DataFrame(stats)
        stats_df.to_csv(ANALYSIS_DIR / "overview_stats.csv", index=False)
        logger.info(f"\nOverview Statistics:")
        logger.info(f"\n{stats_df.to_string(index=False)}")

    return stats


def main():
    logger.info("Starting MMP analysis and visualization")

    # List available MMP databases
    transform_files = sorted(MMP_DIR.glob("*_transforms.csv"))
    logger.info(f"Found {len(transform_files)} transform files")

    for tf in transform_files:
        name = tf.stem.replace('_transforms', '')
        logger.info(f"\n{'='*60}")
        logger.info(f"Analyzing: {name}")
        logger.info(f"{'='*60}")

        transforms = load_transforms(name)
        pairs = load_pairs(name)

        if len(transforms) == 0:
            logger.info(f"  No transforms found for {name}")
            continue

        logger.info(f"  {len(transforms)} transforms, {len(pairs)} pairs")

        # Determine title and property label
        if 'cyp3a4' in name:
            if 'pic50' in name:
                title = 'CYP3A4 Inhibition (pIC50)'
                prop_label = 'Delta pIC50'
            elif 'binary' in name:
                title = 'CYP3A4 Inhibition (Binary)'
                prop_label = 'Delta Inhibition Probability'
            else:
                title = 'CYP3A4 Inhibition (logIC50)'
                prop_label = 'Delta logIC50'
        elif 'microsomal' in name:
            if 'clint' in name:
                title = 'Microsomal Stability (log CLint)'
                prop_label = 'Delta log CLint'
            elif 't12' in name:
                title = 'Microsomal Stability (log t1/2)'
                prop_label = 'Delta log t1/2'
            elif 'binary' in name:
                title = 'HLM Stability (Binary)'
                prop_label = 'Delta Metabolized Probability'
            else:
                title = 'Microsomal Stability (%)'
                prop_label = 'Delta Stability %'
        elif 'hepatocyte' in name:
            if 'clint' in name:
                title = 'Hepatocyte Stability (log CLint)'
                prop_label = 'Delta log CLint'
            else:
                title = 'Hepatocyte Stability (log t1/2)'
                prop_label = 'Delta log t1/2'
        else:
            title = name
            prop_label = 'Delta'

        # Generate visualizations
        plot_top_transforms(transforms, name, title)
        plot_impactful_transforms(transforms, name, title)
        generate_summary_table(transforms, name, title)

        if len(pairs) > 0:
            plot_delta_distribution(pairs, name, title, prop_label)

    # Cross-endpoint analysis
    cross_endpoint_analysis()

    # Overview stats
    generate_overview_stats()

    logger.info("\nAnalysis complete!")


if __name__ == '__main__':
    main()
