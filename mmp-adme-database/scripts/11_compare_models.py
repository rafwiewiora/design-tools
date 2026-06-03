#!/usr/bin/env python
"""
Compare ADME prediction models: XGBoost/LightGBM vs Chemprop D-MPNN.

Generates comparison tables, bar charts, heatmaps, and a summary report.
"""

import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "models"
RESULTS_DIR = Path(__file__).parent.parent / "reports" / "model_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Nice display names for endpoints
ENDPOINT_LABELS = {
    'cyp3a4_binary': 'CYP3A4 Inhibition',
    'cyp1a2_binary': 'CYP1A2 Inhibition',
    'cyp2c9_binary': 'CYP2C9 Inhibition',
    'cyp2c19_binary': 'CYP2C19 Inhibition',
    'cyp2d6_binary': 'CYP2D6 Inhibition',
    'hlm_binary': 'HLM Stability',
    'cyp3a4_pic50': 'CYP3A4 pIC50',
    'cyp2c9_pic50': 'CYP2C9 pIC50',
    'cyp2c19_pic50': 'CYP2C19 pIC50',
    'cyp2d6_pic50': 'CYP2D6 pIC50',
    'microsomal_clint': 'Microsomal CLint',
    'hepatocyte_clint': 'Hepatocyte CLint',
}

MODEL_LABELS = {
    'xgboost': 'XGBoost',
    'lightgbm': 'LightGBM',
    'chemprop_dmpnn': 'Chemprop D-MPNN',
}

MODEL_COLORS = {
    'xgboost': '#2196F3',
    'lightgbm': '#4CAF50',
    'chemprop_dmpnn': '#FF9800',
}


def load_classical_results():
    """Load XGBoost/LightGBM results from model_results.json."""
    results_file = RESULTS_DIR / "model_results.json"
    if results_file.exists():
        with open(results_file) as f:
            return json.load(f)
    return {}


def load_chemprop_results():
    """Load Chemprop model results."""
    results_file = RESULTS_DIR / "chemprop_results.json"
    if results_file.exists():
        with open(results_file) as f:
            return json.load(f)
    return {}


def create_comparison_table(classical_results, chemprop_results):
    """Create a comparison DataFrame across all endpoints and models."""
    rows = []

    # Parse classical ML results
    for endpoint, ep_data in classical_results.items():
        if not isinstance(ep_data, dict) or 'models' not in ep_data:
            continue
        task_type = ep_data.get('task_type', 'unknown')
        n_molecules = ep_data.get('n_molecules', 0)
        for model_data in ep_data['models']:
            model_name = model_data.get('model_name', 'unknown').lower()
            metrics = model_data.get('metrics', {})
            # Filter out zero-valued metrics that were manually reconstructed
            cleaned = {k: v for k, v in metrics.items() if v != 0.0 or k in ('r2',)}
            row = {'endpoint': endpoint, 'model': model_name,
                   'task_type': task_type, 'n_molecules': n_molecules}
            row.update(cleaned)
            rows.append(row)

    # Parse Chemprop results
    cyp_panel_map = {
        'CYP1A2': 'cyp1a2_binary',
        'CYP2C9': 'cyp2c9_binary',
        'CYP2C19': 'cyp2c19_binary',
        'CYP2D6': 'cyp2d6_binary',
    }

    for task_name, task_results in chemprop_results.items():
        if not isinstance(task_results, dict):
            continue

        task_type = task_results.get('task_type', 'unknown')
        n_train = task_results.get('n_train', 0)
        n_test = task_results.get('n_test', 0)

        for key, value in task_results.items():
            if key.startswith('test_') and isinstance(value, dict):
                target = key.replace('test_', '')
                if task_name == 'cyp_panel_multitask' and target in cyp_panel_map:
                    endpoint = cyp_panel_map[target]
                else:
                    endpoint = task_name
                row = {'endpoint': endpoint, 'model': 'chemprop_dmpnn',
                       'task_type': task_type, 'n_molecules': n_train + n_test}
                row.update(value)
                rows.append(row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def get_label(endpoint):
    return ENDPOINT_LABELS.get(endpoint, endpoint.replace('_', ' ').title())


def get_model_label(model):
    return MODEL_LABELS.get(model, model)


def plot_grouped_bar(df, metric, title, ylabel, output_path, ylim=None, baseline=None):
    """Generic grouped bar chart for any metric."""
    sub = df[df[metric].notna()].copy()
    if sub.empty:
        logger.info(f"No data to plot for {metric}")
        return

    # Sort endpoints
    endpoint_order = [e for e in ENDPOINT_LABELS if e in sub['endpoint'].values]
    endpoint_order += [e for e in sub['endpoint'].unique() if e not in endpoint_order]

    pivot = sub.pivot_table(index='endpoint', columns='model', values=metric)
    pivot = pivot.reindex(endpoint_order).dropna(how='all')

    # Order columns
    col_order = [c for c in ['xgboost', 'lightgbm', 'chemprop_dmpnn'] if c in pivot.columns]
    pivot = pivot[col_order]

    fig, ax = plt.subplots(figsize=(max(10, len(pivot) * 1.5), 6))
    x = np.arange(len(pivot))
    width = 0.22
    n_models = len(col_order)

    for i, model in enumerate(col_order):
        offset = (i - (n_models - 1) / 2) * width
        vals = pivot[model].values
        mask = ~np.isnan(vals)
        color = MODEL_COLORS.get(model, f'C{i}')
        bars = ax.bar(x[mask] + offset, vals[mask], width, label=get_model_label(model),
                      color=color, alpha=0.85, edgecolor='white', linewidth=0.5)
        # Value labels
        for bar, val in zip(bars, vals[mask]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([get_label(e) for e in pivot.index], rotation=35, ha='right', fontsize=10)
    if ylim:
        ax.set_ylim(ylim)
    if baseline is not None:
        ax.axhline(y=baseline, color='gray', linestyle='--', alpha=0.4, linewidth=1)
    ax.legend(title='Model', fontsize=10, title_fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Plot saved: {output_path}")


def plot_heatmap(df, output_path):
    """Create a comprehensive heatmap of all metrics across endpoints and models."""
    clf_metrics = ['roc_auc', 'mcc', 'f1']
    reg_metrics = ['r2', 'rmse', 'mae']

    clf_df = df[df['roc_auc'].notna()].copy()
    reg_df = df[df['r2'].notna()].copy()

    if clf_df.empty and reg_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, max(4, len(df['endpoint'].unique()) * 0.6)),
                              gridspec_kw={'width_ratios': [3, 2]})

    # Classification heatmap
    if not clf_df.empty:
        ax = axes[0]
        # Build matrix: rows = endpoint-model, columns = metrics
        clf_rows = []
        for _, row in clf_df.iterrows():
            label = f"{get_label(row['endpoint'])} | {get_model_label(row['model'])}"
            vals = {m: row.get(m, np.nan) for m in clf_metrics}
            vals['label'] = label
            clf_rows.append(vals)

        hdf = pd.DataFrame(clf_rows).set_index('label')
        # Filter out columns that are all NaN or all zero
        hdf = hdf.loc[:, hdf.notna().any() & (hdf != 0).any()]

        if not hdf.empty:
            cmap = plt.cm.RdYlGn
            norm = mcolors.Normalize(vmin=0.5, vmax=1.0)
            im = ax.imshow(hdf.values, cmap=cmap, norm=norm, aspect='auto')
            ax.set_yticks(range(len(hdf)))
            ax.set_yticklabels(hdf.index, fontsize=9)
            ax.set_xticks(range(len(hdf.columns)))
            ax.set_xticklabels([c.upper().replace('_', ' ') for c in hdf.columns], fontsize=10)
            for i in range(len(hdf)):
                for j in range(len(hdf.columns)):
                    val = hdf.iloc[i, j]
                    if not np.isnan(val) and val != 0:
                        ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                                fontsize=8, fontweight='bold',
                                color='white' if val < 0.65 else 'black')
            ax.set_title('Classification Metrics', fontsize=12, fontweight='bold')
            plt.colorbar(im, ax=ax, shrink=0.6)
    else:
        axes[0].set_visible(False)

    # Regression heatmap
    if not reg_df.empty:
        ax = axes[1]
        reg_rows = []
        for _, row in reg_df.iterrows():
            label = f"{get_label(row['endpoint'])} | {get_model_label(row['model'])}"
            vals = {m: row.get(m, np.nan) for m in reg_metrics}
            vals['label'] = label
            reg_rows.append(vals)

        hdf = pd.DataFrame(reg_rows).set_index('label')
        hdf = hdf.loc[:, hdf.notna().any()]

        if not hdf.empty:
            # For regression, R² higher is better, RMSE/MAE lower is better
            # Use separate normalization per column
            im = ax.imshow(np.zeros_like(hdf.values), cmap='RdYlGn', aspect='auto',
                           vmin=0, vmax=1, alpha=0)

            for j, col in enumerate(hdf.columns):
                vals = hdf[col].values
                valid = vals[~np.isnan(vals)]
                if len(valid) == 0:
                    continue
                for i in range(len(hdf)):
                    val = vals[i]
                    if np.isnan(val):
                        continue
                    # Color based on whether higher or lower is better
                    if col == 'r2':
                        color_val = max(0, min(1, (val + 0.1) / 1.1))
                        cmap = plt.cm.RdYlGn
                    else:  # rmse, mae - lower is better
                        color_val = max(0, min(1, 1 - val / 1.5))
                        cmap = plt.cm.RdYlGn
                    bg = cmap(color_val)
                    rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=bg)
                    ax.add_patch(rect)
                    ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                            fontsize=8, fontweight='bold',
                            color='white' if color_val < 0.4 else 'black')

            ax.set_xlim(-0.5, len(hdf.columns) - 0.5)
            ax.set_ylim(len(hdf) - 0.5, -0.5)
            ax.set_yticks(range(len(hdf)))
            ax.set_yticklabels(hdf.index, fontsize=9)
            ax.set_xticks(range(len(hdf.columns)))
            ax.set_xticklabels([c.upper().replace('_', ' ') for c in hdf.columns], fontsize=10)
            ax.set_title('Regression Metrics', fontsize=12, fontweight='bold')
    else:
        axes[1].set_visible(False)

    plt.suptitle('ADME Model Performance Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Heatmap saved: {output_path}")


def generate_summary_report(df, classical_results, chemprop_results):
    """Generate a comprehensive text summary comparing models."""
    lines = []
    lines.append("=" * 78)
    lines.append("  ADME MODEL COMPARISON REPORT")
    lines.append("=" * 78)
    lines.append("")

    lines.append("Models compared:")
    lines.append("  1. XGBoost    - Morgan FP (2048) + RDKit descriptors (196) + MACCS keys")
    lines.append("                  Optuna-tuned (40 trials), 5-fold stratified CV")
    lines.append("  2. LightGBM   - Same features, Optuna-tuned (40 trials), 5-fold stratified CV")
    lines.append("  3. Chemprop   - Directed Message Passing Neural Network (D-MPNN)")
    lines.append("                  Ensemble of 3 models, 80/10/10 random split")
    lines.append("")

    # Dataset sizes
    lines.append("-" * 78)
    lines.append("  DATASET SIZES")
    lines.append("-" * 78)
    endpoints_seen = set()
    for endpoint in df['endpoint'].unique():
        ep_rows = df[df['endpoint'] == endpoint]
        n = ep_rows['n_molecules'].max()
        if n and n > 0:
            lines.append(f"  {get_label(endpoint):30s}  {int(n):>6,} molecules")
            endpoints_seen.add(endpoint)
    lines.append("")

    # Classification endpoints
    clf_df = df[df['roc_auc'].notna()]
    if not clf_df.empty:
        lines.append("-" * 78)
        lines.append("  CLASSIFICATION ENDPOINTS")
        lines.append("-" * 78)
        lines.append("")
        lines.append(f"  {'Endpoint':<25s} {'Model':<20s} {'AUC':>8s} {'MCC':>8s} {'F1':>8s}")
        lines.append("  " + "-" * 74)

        endpoint_order = [e for e in ENDPOINT_LABELS if e in clf_df['endpoint'].values]
        endpoint_order += [e for e in clf_df['endpoint'].unique() if e not in endpoint_order]

        for endpoint in endpoint_order:
            ep_df = clf_df[clf_df['endpoint'] == endpoint].sort_values('roc_auc', ascending=False)
            best_auc = ep_df['roc_auc'].max()
            for idx, (_, row) in enumerate(ep_df.iterrows()):
                ep_label = get_label(endpoint) if idx == 0 else ""
                auc = row.get('roc_auc', np.nan)
                mcc = row.get('mcc', np.nan)
                f1 = row.get('f1', np.nan)
                auc_str = f"{auc:.4f}" if pd.notna(auc) else "  -"
                mcc_str = f"{mcc:.4f}" if pd.notna(mcc) and mcc != 0 else "  -"
                f1_str = f"{f1:.4f}" if pd.notna(f1) and f1 != 0 else "  -"
                marker = " *" if auc == best_auc else ""
                lines.append(f"  {ep_label:<25s} {get_model_label(row['model']):<20s} "
                           f"{auc_str:>8s} {mcc_str:>8s} {f1_str:>8s}{marker}")
            lines.append("")

        lines.append("  * = best model for endpoint")
        lines.append("")

    # Regression endpoints
    reg_df = df[df['r2'].notna()]
    if not reg_df.empty:
        lines.append("-" * 78)
        lines.append("  REGRESSION ENDPOINTS")
        lines.append("-" * 78)
        lines.append("")
        lines.append(f"  {'Endpoint':<25s} {'Model':<20s} {'R²':>8s} {'RMSE':>8s} {'MAE':>8s}")
        lines.append("  " + "-" * 74)

        endpoint_order = [e for e in ENDPOINT_LABELS if e in reg_df['endpoint'].values]
        endpoint_order += [e for e in reg_df['endpoint'].unique() if e not in endpoint_order]

        for endpoint in endpoint_order:
            ep_df = reg_df[reg_df['endpoint'] == endpoint].sort_values('r2', ascending=False)
            best_r2 = ep_df['r2'].max()
            for idx, (_, row) in enumerate(ep_df.iterrows()):
                ep_label = get_label(endpoint) if idx == 0 else ""
                r2 = row.get('r2', np.nan)
                rmse = row.get('rmse', np.nan)
                mae = row.get('mae', np.nan)
                r2_str = f"{r2:.4f}" if pd.notna(r2) else "  -"
                rmse_str = f"{rmse:.4f}" if pd.notna(rmse) and rmse != 0 else "  -"
                mae_str = f"{mae:.4f}" if pd.notna(mae) and mae != 0 else "  -"
                marker = " *" if r2 == best_r2 else ""
                lines.append(f"  {ep_label:<25s} {get_model_label(row['model']):<20s} "
                           f"{r2_str:>8s} {rmse_str:>8s} {mae_str:>8s}{marker}")
            lines.append("")

        lines.append("  * = best model for endpoint")
        lines.append("")

    # Key findings
    lines.append("=" * 78)
    lines.append("  KEY FINDINGS")
    lines.append("=" * 78)
    lines.append("")

    # Count wins per model type
    clf_wins = {}
    if not clf_df.empty:
        for endpoint in clf_df['endpoint'].unique():
            ep_df = clf_df[clf_df['endpoint'] == endpoint]
            best = ep_df.loc[ep_df['roc_auc'].idxmax()]['model']
            clf_wins[best] = clf_wins.get(best, 0) + 1

    reg_wins = {}
    if not reg_df.empty:
        for endpoint in reg_df['endpoint'].unique():
            ep_df = reg_df[reg_df['endpoint'] == endpoint]
            best = ep_df.loc[ep_df['r2'].idxmax()]['model']
            reg_wins[best] = reg_wins.get(best, 0) + 1

    total_wins = {}
    for d in [clf_wins, reg_wins]:
        for k, v in d.items():
            total_wins[k] = total_wins.get(k, 0) + v

    lines.append("  Model wins (best on endpoint):")
    for model, count in sorted(total_wins.items(), key=lambda x: -x[1]):
        clf_w = clf_wins.get(model, 0)
        reg_w = reg_wins.get(model, 0)
        parts = []
        if clf_w: parts.append(f"{clf_w} classification")
        if reg_w: parts.append(f"{reg_w} regression")
        lines.append(f"    {get_model_label(model):20s}  {count} total ({', '.join(parts)})")
    lines.append("")

    # Average metrics per model type
    if not clf_df.empty:
        lines.append("  Average classification metrics:")
        for model in ['xgboost', 'lightgbm', 'chemprop_dmpnn']:
            sub = clf_df[clf_df['model'] == model]
            if not sub.empty:
                avg_auc = sub['roc_auc'].mean()
                avg_mcc = sub['mcc'].mean()
                lines.append(f"    {get_model_label(model):20s}  avg AUC={avg_auc:.4f}  avg MCC={avg_mcc:.4f}  "
                           f"(n={len(sub['endpoint'].unique())} endpoints)")
        lines.append("")

    if not reg_df.empty:
        lines.append("  Average regression metrics:")
        for model in ['xgboost', 'lightgbm', 'chemprop_dmpnn']:
            sub = reg_df[reg_df['model'] == model]
            if not sub.empty:
                avg_r2 = sub['r2'].mean()
                avg_rmse = sub['rmse'].mean()
                lines.append(f"    {get_model_label(model):20s}  avg R²={avg_r2:.4f}  avg RMSE={avg_rmse:.4f}  "
                           f"(n={len(sub['endpoint'].unique())} endpoints)")
        lines.append("")

    # Observations
    lines.append("-" * 78)
    lines.append("  OBSERVATIONS")
    lines.append("-" * 78)
    lines.append("")

    # Check if classical ML consistently beats chemprop or vice versa
    if not clf_df.empty:
        classical_models = {'xgboost', 'lightgbm'}
        for endpoint in clf_df['endpoint'].unique():
            ep_df = clf_df[clf_df['endpoint'] == endpoint]
            classical_best = ep_df[ep_df['model'].isin(classical_models)]['roc_auc'].max()
            chemprop_val = ep_df[ep_df['model'] == 'chemprop_dmpnn']['roc_auc']
            if not chemprop_val.empty and pd.notna(classical_best):
                diff = classical_best - chemprop_val.values[0]
                if abs(diff) > 0.01:
                    winner = "Classical ML" if diff > 0 else "Chemprop"
                    lines.append(f"  {get_label(endpoint)}: {winner} leads by {abs(diff):.4f} AUC")

    if not reg_df.empty:
        for endpoint in reg_df['endpoint'].unique():
            ep_df = reg_df[reg_df['endpoint'] == endpoint]
            classical_models = {'xgboost', 'lightgbm'}
            classical = ep_df[ep_df['model'].isin(classical_models)]
            chemprop = ep_df[ep_df['model'] == 'chemprop_dmpnn']
            if not classical.empty and not chemprop.empty:
                classical_best_r2 = classical['r2'].max()
                chemprop_r2 = chemprop['r2'].values[0]
                diff = classical_best_r2 - chemprop_r2
                if abs(diff) > 0.01:
                    winner = "Classical ML" if diff > 0 else "Chemprop"
                    lines.append(f"  {get_label(endpoint)}: {winner} leads by {abs(diff):.4f} R²")

    lines.append("")
    lines.append("=" * 78)
    lines.append("")

    return "\n".join(lines)


def main():
    logger.info("Comparing ADME prediction models")

    classical_results = load_classical_results()
    chemprop_results = load_chemprop_results()

    if not classical_results and not chemprop_results:
        logger.warning("No model results found. Run model training scripts first.")
        return

    logger.info(f"Classical ML endpoints: {list(classical_results.keys()) if classical_results else 'none'}")
    logger.info(f"Chemprop endpoints: {list(chemprop_results.keys()) if chemprop_results else 'none'}")

    df = create_comparison_table(classical_results, chemprop_results)

    if df.empty:
        logger.warning("No comparable results found")
        return

    logger.info(f"\nComparison table ({len(df)} rows):")
    logger.info(df.to_string())

    # Save table
    df.to_csv(RESULTS_DIR / 'model_comparison.csv', index=False)

    # Classification plots
    plot_grouped_bar(df, 'roc_auc', 'Classification: ROC AUC', 'ROC AUC',
                     RESULTS_DIR / 'comparison_classification_auc.png',
                     ylim=(0.5, 1.02), baseline=0.5)
    plot_grouped_bar(df, 'mcc', 'Classification: Matthews Correlation Coefficient', 'MCC',
                     RESULTS_DIR / 'comparison_classification_mcc.png',
                     ylim=(0, 1.0), baseline=0)

    # Regression plots
    plot_grouped_bar(df, 'r2', 'Regression: R² Score', 'R²',
                     RESULTS_DIR / 'comparison_regression_r2.png',
                     ylim=(-0.2, 1.0), baseline=0)
    plot_grouped_bar(df, 'rmse', 'Regression: RMSE (lower is better)', 'RMSE',
                     RESULTS_DIR / 'comparison_regression_rmse.png')

    # Heatmap
    plot_heatmap(df, RESULTS_DIR / 'comparison_heatmap.png')

    # Report
    report = generate_summary_report(df, classical_results, chemprop_results)
    report_path = RESULTS_DIR / 'model_comparison_report.txt'
    with open(report_path, 'w') as f:
        f.write(report)
    logger.info(f"\nReport saved: {report_path}")
    print(report)


if __name__ == '__main__':
    main()
