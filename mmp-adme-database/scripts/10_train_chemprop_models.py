#!/usr/bin/env python
"""
Train Chemprop D-MPNN models for ADME property prediction.

Based on findings from the OpenADMET ExpansionRx challenge where Chemprop
was used by 13 of the top 20 performers. Uses multitask learning where
beneficial and ensemble averaging for robust predictions.

Endpoints:
1. CYP3A4 binary inhibition (classification)
2. CYP3A4 pIC50 (regression)
3. CYP panel multitask (CYP1A2, CYP2C9, CYP2C19, CYP2D6 - classification)
4. Microsomal CLint (regression)
5. HLM binary stability (classification)
6. Hepatocyte CLint (regression)
"""

import json
import logging
import tempfile
import shutil
import numpy as np
import pandas as pd
from pathlib import Path

from rdkit import Chem

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODEL_DIR = Path(__file__).parent.parent / "models" / "chemprop"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path(__file__).parent.parent / "reports" / "model_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def validate_smiles(smiles):
    """Return canonical SMILES if valid, else None."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except:
        return None


def prepare_chemprop_data(df, smiles_col, value_cols, output_dir, task_name):
    """Prepare CSV files for chemprop training."""
    df_clean = df.copy()

    # Validate SMILES
    df_clean['valid_smiles'] = df_clean[smiles_col].apply(validate_smiles)
    df_clean = df_clean[df_clean['valid_smiles'].notna()]

    # Prepare output
    cols = ['valid_smiles'] + (value_cols if isinstance(value_cols, list) else [value_cols])
    out_df = df_clean[cols].copy()
    out_df = out_df.rename(columns={'valid_smiles': 'smiles'})
    out_df = out_df.dropna()

    # Split: 80/10/10
    np.random.seed(42)
    n = len(out_df)
    indices = np.random.permutation(n)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_df = out_df.iloc[indices[:train_end]]
    val_df = out_df.iloc[indices[train_end:val_end]]
    test_df = out_df.iloc[indices[val_end:]]

    train_path = output_dir / f'{task_name}_train.csv'
    val_path = output_dir / f'{task_name}_val.csv'
    test_path = output_dir / f'{task_name}_test.csv'

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    logger.info(f"  Data split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_path, val_path, test_path


def train_chemprop_model(task_name, train_path, val_path, test_path,
                         task_type='classification', target_columns=None,
                         epochs=50, ensemble_size=5):
    """Train a Chemprop model using the Python API."""
    import torch
    from chemprop import data as chemprop_data
    from chemprop import models as chemprop_models
    from chemprop import nn as chemprop_nn
    from chemprop import featurizers

    logger.info(f"\n{'='*60}")
    logger.info(f"Training Chemprop D-MPNN: {task_name} ({task_type})")
    logger.info(f"{'='*60}")

    # Load data
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    smiles_train = train_df['smiles'].tolist()
    smiles_val = val_df['smiles'].tolist()
    smiles_test = test_df['smiles'].tolist()

    if target_columns is None:
        target_columns = [c for c in train_df.columns if c != 'smiles']

    Y_train = train_df[target_columns].values
    Y_val = val_df[target_columns].values
    Y_test = test_df[target_columns].values

    n_tasks = len(target_columns)

    # Build datasets using from_smi
    def make_datapoints(smiles_list, Y):
        points = []
        for smi, y in zip(smiles_list, Y):
            try:
                dp = chemprop_data.MoleculeDatapoint.from_smi(smi, y=y.tolist())
                points.append(dp)
            except Exception:
                continue
        return points

    train_data = make_datapoints(smiles_train, Y_train)
    val_data = make_datapoints(smiles_val, Y_val)
    test_data = make_datapoints(smiles_test, Y_test)

    train_dset = chemprop_data.MoleculeDataset(train_data)
    val_dset = chemprop_data.MoleculeDataset(val_data)
    test_dset = chemprop_data.MoleculeDataset(test_data)

    # Build dataloaders
    train_loader = chemprop_data.build_dataloader(train_dset, batch_size=64, shuffle=True)
    val_loader = chemprop_data.build_dataloader(val_dset, batch_size=64, shuffle=False)
    test_loader = chemprop_data.build_dataloader(test_dset, batch_size=64, shuffle=False)

    # Train ensemble
    all_test_preds = []
    all_val_preds = []

    for i in range(ensemble_size):
        logger.info(f"  Training ensemble member {i+1}/{ensemble_size}...")

        # Build model
        mp = chemprop_nn.BondMessagePassing()

        if task_type == 'classification':
            output_transform = chemprop_nn.BinaryClassificationFFN(n_tasks=n_tasks)
        else:
            output_transform = chemprop_nn.RegressionFFN(n_tasks=n_tasks)

        agg = chemprop_nn.MeanAggregation()
        model = chemprop_models.MPNN(
            message_passing=mp,
            agg=agg,
            predictor=output_transform,
            batch_norm=True,
        )

        # Train
        import lightning.pytorch as pl
        trainer = pl.Trainer(
            max_epochs=epochs,
            enable_progress_bar=False,
            enable_model_summary=False,
            accelerator='cpu',
            logger=False,
            enable_checkpointing=False,
        )

        trainer.fit(model, train_loader, val_loader)

        # Predict
        test_preds = trainer.predict(model, test_loader)
        val_preds = trainer.predict(model, val_loader)

        test_preds_flat = torch.cat(test_preds).numpy()
        val_preds_flat = torch.cat(val_preds).numpy()

        all_test_preds.append(test_preds_flat)
        all_val_preds.append(val_preds_flat)

        # Save model
        model_path = MODEL_DIR / f'{task_name}_ensemble_{i}.pt'
        torch.save(model.state_dict(), model_path)

    # Average ensemble predictions
    test_preds_avg = np.mean(all_test_preds, axis=0)
    val_preds_avg = np.mean(all_val_preds, axis=0)

    # Evaluate
    from sklearn.metrics import roc_auc_score, r2_score, mean_squared_error, mean_absolute_error
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

    Y_test_clean = np.array([d.y for d in test_data])
    Y_val_clean = np.array([d.y for d in val_data])

    results = {'task_name': task_name, 'task_type': task_type,
               'n_train': len(train_data), 'n_val': len(val_data), 'n_test': len(test_data),
               'ensemble_size': ensemble_size, 'epochs': epochs,
               'target_columns': target_columns}

    if task_type == 'classification':
        for j, col in enumerate(target_columns):
            y_true = Y_test_clean[:, j]
            y_pred = test_preds_avg[:, j]

            valid_mask = ~np.isnan(y_true)
            y_true_v = y_true[valid_mask]
            y_pred_v = y_pred[valid_mask]

            if len(y_true_v) > 0 and len(np.unique(y_true_v)) > 1:
                metrics = {
                    'roc_auc': float(roc_auc_score(y_true_v, y_pred_v)),
                    'accuracy': float(accuracy_score(y_true_v, (y_pred_v >= 0.5).astype(int))),
                    'f1': float(f1_score(y_true_v, (y_pred_v >= 0.5).astype(int))),
                    'mcc': float(matthews_corrcoef(y_true_v, (y_pred_v >= 0.5).astype(int))),
                }
                results[f'test_{col}'] = metrics
                logger.info(f"  Test {col}: AUC={metrics['roc_auc']:.4f}, MCC={metrics['mcc']:.4f}")
    else:
        for j, col in enumerate(target_columns):
            y_true = Y_test_clean[:, j]
            y_pred = test_preds_avg[:, j]

            valid_mask = ~np.isnan(y_true)
            y_true_v = y_true[valid_mask]
            y_pred_v = y_pred[valid_mask]

            if len(y_true_v) > 0:
                metrics = {
                    'r2': float(r2_score(y_true_v, y_pred_v)),
                    'rmse': float(np.sqrt(mean_squared_error(y_true_v, y_pred_v))),
                    'mae': float(mean_absolute_error(y_true_v, y_pred_v)),
                }
                results[f'test_{col}'] = metrics
                logger.info(f"  Test {col}: R²={metrics['r2']:.4f}, RMSE={metrics['rmse']:.4f}")

    return results


def train_with_cli_fallback(task_name, train_path, val_path, test_path,
                            task_type='classification', target_columns=None,
                            epochs=50, ensemble_size=3):
    """Train using chemprop CLI as fallback if API fails."""
    import subprocess

    logger.info(f"\n{'='*60}")
    logger.info(f"Training Chemprop D-MPNN (CLI): {task_name} ({task_type})")
    logger.info(f"{'='*60}")

    model_dir = MODEL_DIR / task_name
    model_dir.mkdir(exist_ok=True)

    cmd = [
        'chemprop', 'train',
        '--data-path', str(train_path),
        '--val-path', str(val_path),
        '--test-path', str(test_path),
        '--task-type', task_type,
        '--output-dir', str(model_dir),
        '--epochs', str(epochs),
        '--ensemble-size', str(ensemble_size),
        '--batch-size', '64',
        '--num-workers', '0',
    ]

    logger.info(f"  Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

    if result.returncode != 0:
        logger.error(f"  Chemprop CLI failed: {result.stderr[:500]}")
        return None

    logger.info(f"  Training complete")

    # Parse results from output
    results = {'task_name': task_name, 'task_type': task_type}

    # Read test predictions if available
    pred_file = model_dir / 'test_preds.csv'
    if pred_file.exists():
        preds = pd.read_csv(pred_file)
        test_df = pd.read_csv(test_path)

        from sklearn.metrics import (roc_auc_score, r2_score, mean_squared_error,
                                     mean_absolute_error, accuracy_score, f1_score,
                                     matthews_corrcoef)

        if target_columns is None:
            target_columns = [c for c in test_df.columns if c != 'smiles']

        for col in target_columns:
            if col in preds.columns and col in test_df.columns:
                y_true = test_df[col].dropna()
                y_pred = preds[col].iloc[:len(y_true)]

                if task_type == 'classification' and len(np.unique(y_true)) > 1:
                    y_pred_binary = (y_pred >= 0.5).astype(int)
                    results[f'test_{col}'] = {
                        'roc_auc': float(roc_auc_score(y_true, y_pred)),
                        'accuracy': float(accuracy_score(y_true, y_pred_binary)),
                        'f1': float(f1_score(y_true, y_pred_binary, zero_division=0)),
                        'mcc': float(matthews_corrcoef(y_true, y_pred_binary)),
                    }
                elif task_type == 'regression':
                    results[f'test_{col}'] = {
                        'r2': float(r2_score(y_true, y_pred)),
                        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
                        'mae': float(mean_absolute_error(y_true, y_pred)),
                    }

    return results


def main():
    logger.info("Training Chemprop D-MPNN models for ADME prediction")
    logger.info(f"Models: {MODEL_DIR}")

    # Load existing results to enable resume
    results_file = RESULTS_DIR / 'chemprop_results.json'
    if results_file.exists():
        with open(results_file) as f:
            all_results = json.load(f)
        logger.info(f"Loaded existing results for {len(all_results)} endpoints: {list(all_results.keys())}")
    else:
        all_results = {}

    data_dir = MODEL_DIR / 'data'
    data_dir.mkdir(exist_ok=True)

    def should_skip(name):
        if name in all_results:
            logger.info(f"  Skipping {name} (already trained)")
            return True
        return False

    def save_intermediate():
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"  Saved intermediate results ({len(all_results)} endpoints)")

    # =========================================================================
    # 1. CYP3A4 Binary Classification
    # =========================================================================
    cyp_binary_file = PROCESSED_DIR / "cyp3a4_binary.csv"
    if cyp_binary_file.exists() and not should_skip('cyp3a4_binary'):
        df = pd.read_csv(cyp_binary_file)
        if 'inhibitor' in df.columns and len(df) > 100:
            train_p, val_p, test_p = prepare_chemprop_data(
                df, 'canonical_smiles', ['inhibitor'], data_dir, 'cyp3a4_binary')
            try:
                results = train_chemprop_model(
                    'cyp3a4_binary', train_p, val_p, test_p,
                    'classification', ['inhibitor'], epochs=30, ensemble_size=3)
                all_results['cyp3a4_binary'] = results
                save_intermediate()
            except Exception as e:
                logger.warning(f"  API training failed: {e}")
                logger.info("  Trying CLI fallback...")
                results = train_with_cli_fallback(
                    'cyp3a4_binary', train_p, val_p, test_p,
                    'classification', ['inhibitor'], epochs=30, ensemble_size=3)
                if results:
                    all_results['cyp3a4_binary'] = results
                    save_intermediate()

    # =========================================================================
    # 2. CYP3A4 pIC50 Regression
    # =========================================================================
    cyp_quant_file = PROCESSED_DIR / "cyp3a4_quantitative.csv"
    if cyp_quant_file.exists() and not should_skip('cyp3a4_pic50'):
        df = pd.read_csv(cyp_quant_file)
        if 'pvalue' in df.columns and len(df) > 100:
            train_p, val_p, test_p = prepare_chemprop_data(
                df, 'canonical_smiles', ['pvalue'], data_dir, 'cyp3a4_pic50')
            try:
                results = train_chemprop_model(
                    'cyp3a4_pic50', train_p, val_p, test_p,
                    'regression', ['pvalue'], epochs=50, ensemble_size=3)
                all_results['cyp3a4_pic50'] = results
                save_intermediate()
            except Exception as e:
                logger.warning(f"  API training failed: {e}")
                results = train_with_cli_fallback(
                    'cyp3a4_pic50', train_p, val_p, test_p,
                    'regression', ['pvalue'], epochs=50, ensemble_size=3)
                if results:
                    all_results['cyp3a4_pic50'] = results
                    save_intermediate()

    # =========================================================================
    # 3. CYP Panel Multitask (if data exists per-isoform)
    # =========================================================================
    panel_file = PROCESSED_DIR / "cyp_panel_all.csv"
    if panel_file.exists() and not should_skip('cyp_panel_multitask'):
        panel_df = pd.read_csv(panel_file)
        # Build multitask dataset - one column per CYP isoform
        binary_data = panel_df[panel_df['value_type'] == 'binary_inhibition']
        if len(binary_data) > 100:
            # Pivot: SMILES -> CYP1A2, CYP2C9, CYP2C19, CYP2D6 (binary labels)
            # Use majority vote for conflicting labels (median of 0/1 can produce 0.5)
            pivot = binary_data.groupby(['canonical_smiles', 'cyp_isoform'])['value'].apply(
                lambda x: float(round(x.mean()))
            ).unstack()
            pivot = pivot.reset_index().rename(columns={'canonical_smiles': 'smiles'})

            cyp_cols = [c for c in pivot.columns if c.startswith('CYP')]
            if len(cyp_cols) >= 2 and len(pivot) > 200:
                logger.info(f"CYP Panel multitask: {len(pivot)} molecules, {len(cyp_cols)} targets")

                # Save data
                pivot_clean = pivot[['smiles'] + cyp_cols].dropna(subset=['smiles'])
                pivot_clean.to_csv(data_dir / 'cyp_panel_multitask.csv', index=False)

                train_p, val_p, test_p = prepare_chemprop_data(
                    pivot_clean, 'smiles', cyp_cols, data_dir, 'cyp_panel_multitask')
                try:
                    results = train_chemprop_model(
                        'cyp_panel_multitask', train_p, val_p, test_p,
                        'classification', cyp_cols, epochs=30, ensemble_size=3)
                    all_results['cyp_panel_multitask'] = results
                    save_intermediate()
                except Exception as e:
                    logger.warning(f"  CYP panel training failed: {e}")

    # =========================================================================
    # 3b. CYP Panel pIC50 Regression (CYP2C9, CYP2C19, CYP2D6)
    # =========================================================================
    for cyp_iso in ['cyp2c9', 'cyp2c19', 'cyp2d6']:
        if should_skip(f'{cyp_iso}_pic50'):
            continue
        cyp_file = PROCESSED_DIR / f"cyp_{cyp_iso}_all.csv"
        if not cyp_file.exists():
            continue
        cyp_df = pd.read_csv(cyp_file)
        ic50_data = cyp_df[cyp_df['value_type'] == 'IC50'].copy()
        # Filter reasonable IC50 range: 1 nM to 100 µM
        ic50_data = ic50_data[(ic50_data['value'] >= 1) & (ic50_data['value'] <= 100000)]
        if len(ic50_data) < 200:
            continue
        # Convert IC50 (nM) to pIC50 = 9 - log10(IC50_nM)
        ic50_data['pIC50'] = 9 - np.log10(ic50_data['value'])
        ic50_agg = ic50_data.groupby('canonical_smiles')['pIC50'].median().reset_index()
        logger.info(f"{cyp_iso}_pic50: {len(ic50_agg)} molecules, "
                    f"pIC50 range {ic50_agg['pIC50'].min():.2f}-{ic50_agg['pIC50'].max():.2f}")

        train_p, val_p, test_p = prepare_chemprop_data(
            ic50_agg, 'canonical_smiles', ['pIC50'], data_dir, f'{cyp_iso}_pic50')
        try:
            results = train_chemprop_model(
                f'{cyp_iso}_pic50', train_p, val_p, test_p,
                'regression', ['pIC50'], epochs=50, ensemble_size=3)
            all_results[f'{cyp_iso}_pic50'] = results
            save_intermediate()
        except Exception as e:
            logger.warning(f"  {cyp_iso} pIC50 training failed: {e}")

    # =========================================================================
    # 4. Microsomal CLint Regression
    # =========================================================================
    micro_file = PROCESSED_DIR / "microsomal_human.csv"
    if not micro_file.exists():
        micro_file = PROCESSED_DIR / "microsomal_all.csv"

    if micro_file.exists():
        df = pd.read_csv(micro_file)

        # CLint regression
        if not should_skip('microsomal_clint'):
            clint = df[df['value_type'] == 'CLint'].copy()
            clint = clint[clint['value'].notna() & (clint['value'] > 0)]
            if len(clint) > 100:
                clint['log_clint'] = np.log10(clint['value'])
                clint_agg = clint.groupby('canonical_smiles')['log_clint'].median().reset_index()
                train_p, val_p, test_p = prepare_chemprop_data(
                    clint_agg, 'canonical_smiles', ['log_clint'], data_dir, 'microsomal_clint')
                try:
                    results = train_chemprop_model(
                        'microsomal_clint', train_p, val_p, test_p,
                        'regression', ['log_clint'], epochs=50, ensemble_size=3)
                    all_results['microsomal_clint'] = results
                    save_intermediate()
                except Exception as e:
                    logger.warning(f"  Microsomal CLint training failed: {e}")

        # HLM binary classification
        if not should_skip('hlm_binary'):
            hlm = df[df['value_type'] == 'stability_binary']
            hlm_human = hlm[hlm['species'] == 'human']
            if len(hlm_human) > 100:
                hlm_agg = hlm_human.groupby('canonical_smiles')['value'].median().reset_index()
                hlm_agg['stable'] = (hlm_agg['value'] >= 0.5).astype(int)
                train_p, val_p, test_p = prepare_chemprop_data(
                    hlm_agg, 'canonical_smiles', ['stable'], data_dir, 'hlm_binary')
                try:
                    results = train_chemprop_model(
                        'hlm_binary', train_p, val_p, test_p,
                        'classification', ['stable'], epochs=30, ensemble_size=3)
                    all_results['hlm_binary'] = results
                    save_intermediate()
                except Exception as e:
                    logger.warning(f"  HLM binary training failed: {e}")

    # =========================================================================
    # 5. Hepatocyte CLint Regression
    # =========================================================================
    hepato_file = PROCESSED_DIR / "hepatocyte_human.csv"
    if not hepato_file.exists():
        hepato_file = PROCESSED_DIR / "hepatocyte_all.csv"

    if hepato_file.exists() and not should_skip('hepatocyte_clint'):
        df = pd.read_csv(hepato_file)
        clint = df[df['value_type'] == 'CLint'].copy()
        clint = clint[clint['value'].notna() & (clint['value'] > 0)]
        if len(clint) > 100:
            clint['log_clint'] = np.log10(clint['value'])
            clint_agg = clint.groupby('canonical_smiles')['log_clint'].median().reset_index()
            train_p, val_p, test_p = prepare_chemprop_data(
                clint_agg, 'canonical_smiles', ['log_clint'], data_dir, 'hepatocyte_clint')
            try:
                results = train_chemprop_model(
                    'hepatocyte_clint', train_p, val_p, test_p,
                    'regression', ['log_clint'], epochs=50, ensemble_size=3)
                all_results['hepatocyte_clint'] = results
                save_intermediate()
            except Exception as e:
                logger.warning(f"  Hepatocyte CLint training failed: {e}")

    # =========================================================================
    # Summary
    # =========================================================================
    logger.info("\n" + "="*70)
    logger.info("CHEMPROP MODEL TRAINING SUMMARY")
    logger.info("="*70)

    for task_name, res in all_results.items():
        logger.info(f"\n{task_name}:")
        for k, v in res.items():
            if k.startswith('test_'):
                logger.info(f"  {k}: {v}")

    # Save results
    with open(RESULTS_DIR / 'chemprop_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    logger.info(f"\nResults saved to {RESULTS_DIR / 'chemprop_results.json'}")
    logger.info("Done!")


if __name__ == '__main__':
    main()
