#!/usr/bin/env python
"""
Build ADME prediction models for CYP inhibition, microsomal stability, and hepatocyte stability.

Approaches:
1. Morgan fingerprint + XGBoost/LightGBM (strong baseline)
2. Physicochemical descriptors + gradient boosting
3. Combined fingerprint + descriptor models
4. Optuna hyperparameter optimization

Outputs:
- Trained models (joblib)
- Performance metrics (JSON)
- Prediction plots
- Feature importance analysis
"""

import json
import logging
import warnings
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit import DataStructs

from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import (
    roc_auc_score, accuracy_score, balanced_accuracy_score,
    mean_squared_error, r2_score, mean_absolute_error,
    precision_score, recall_score, f1_score,
    matthews_corrcoef
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import optuna

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path(__file__).parent.parent / "reports" / "model_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Feature Generation
# =============================================================================

def smiles_to_morgan_fp(smiles, radius=2, nbits=2048):
    """Convert SMILES to Morgan fingerprint bit vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
    arr = np.zeros(nbits, dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def smiles_to_rdkit_descriptors(smiles):
    """Compute RDKit 2D descriptors for a molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    desc = {
        'MolWt': Descriptors.MolWt(mol),
        'LogP': Descriptors.MolLogP(mol),
        'HBA': Descriptors.NumHAcceptors(mol),
        'HBD': Descriptors.NumHDonors(mol),
        'TPSA': Descriptors.TPSA(mol),
        'RotBonds': Descriptors.NumRotatableBonds(mol),
        'RingCount': Descriptors.RingCount(mol),
        'AromaticRings': Descriptors.NumAromaticRings(mol),
        'HeavyAtoms': mol.GetNumHeavyAtoms(),
        'FractionCSP3': Descriptors.FractionCSP3(mol),
        'NumHeteroatoms': Descriptors.NumHeteroatoms(mol),
        'MR': Descriptors.MolMR(mol),
        'NumAliphaticRings': Descriptors.NumAliphaticRings(mol),
        'NumSaturatedRings': Descriptors.NumSaturatedRings(mol),
        'NumAromaticHeterocycles': Descriptors.NumAromaticHeterocycles(mol),
        'NHOHCount': Descriptors.NHOHCount(mol),
        'NOCount': Descriptors.NOCount(mol),
        'NumRadicalElectrons': Descriptors.NumRadicalElectrons(mol),
        'NumValenceElectrons': Descriptors.NumValenceElectrons(mol),
        'LabuteASA': Descriptors.LabuteASA(mol),
        'BalabanJ': Descriptors.BalabanJ(mol) if Descriptors.RingCount(mol) > 0 else 0,
        'BertzCT': Descriptors.BertzCT(mol),
        'Chi0n': Descriptors.Chi0n(mol),
        'Chi1n': Descriptors.Chi1n(mol),
        'HallKierAlpha': Descriptors.HallKierAlpha(mol),
        'Kappa1': Descriptors.Kappa1(mol),
        'Kappa2': Descriptors.Kappa2(mol),
        'MaxPartialCharge': Descriptors.MaxPartialCharge(mol),
        'MinPartialCharge': Descriptors.MinPartialCharge(mol),
    }

    # MACCS keys as additional features
    maccs = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
    maccs_arr = np.zeros(167, dtype=np.int8)
    DataStructs.ConvertToNumpyArray(maccs, maccs_arr)
    for i in range(167):
        desc[f'MACCS_{i}'] = maccs_arr[i]

    return desc


def prepare_features(df, smiles_col='canonical_smiles', fp_radius=2, fp_bits=2048):
    """Generate combined feature matrix from SMILES."""
    logger.info(f"  Generating features for {len(df)} molecules...")

    # Morgan fingerprints
    fps = []
    desc_list = []
    valid_indices = []

    for idx, row in df.iterrows():
        smi = row[smiles_col]
        fp = smiles_to_morgan_fp(smi, radius=fp_radius, nbits=fp_bits)
        desc = smiles_to_rdkit_descriptors(smi)

        if fp is not None and desc is not None:
            fps.append(fp)
            desc_list.append(desc)
            valid_indices.append(idx)

    fp_matrix = np.array(fps)
    desc_df = pd.DataFrame(desc_list)

    # Handle NaN/inf in descriptors
    desc_df = desc_df.replace([np.inf, -np.inf], np.nan)
    desc_df = desc_df.fillna(0)

    # Combine fingerprints + descriptors
    X_combined = np.hstack([fp_matrix, desc_df.values])
    feature_names = [f'Morgan_{i}' for i in range(fp_bits)] + list(desc_df.columns)

    logger.info(f"  Features: {X_combined.shape[1]} ({fp_bits} FP + {len(desc_df.columns)} descriptors)")
    logger.info(f"  Valid molecules: {len(valid_indices)}/{len(df)}")

    return X_combined, feature_names, valid_indices


# =============================================================================
# Model Training with Optuna
# =============================================================================

def optimize_xgb_classifier(X, y, n_trials=50, cv_folds=5):
    """Optimize XGBoost classifier with Optuna."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'scale_pos_weight': trial.suggest_float('scale_pos_weight', 0.5, 5.0),
            'tree_method': 'hist',
            'random_state': 42,
            'n_jobs': -1,
        }

        model = xgb.XGBClassifier(**params, eval_metric='logloss',
                                    early_stopping_rounds=50)
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = []

        for train_idx, val_idx in skf.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     verbose=False)
            y_pred = model.predict_proba(X_val)[:, 1]
            scores.append(roc_auc_score(y_val, y_pred))

        return np.mean(scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return study.best_params


def optimize_xgb_regressor(X, y, n_trials=50, cv_folds=5):
    """Optimize XGBoost regressor with Optuna."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'tree_method': 'hist',
            'random_state': 42,
            'n_jobs': -1,
        }

        model = xgb.XGBRegressor(**params, early_stopping_rounds=50)
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = []

        for train_idx, val_idx in kf.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     verbose=False)
            y_pred = model.predict(X_val)
            scores.append(r2_score(y_val, y_pred))

        return np.mean(scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return study.best_params


def optimize_lgbm_classifier(X, y, n_trials=50, cv_folds=5):
    """Optimize LightGBM classifier with Optuna."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 200),
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1,
        }

        model = lgb.LGBMClassifier(**params)
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = []

        for train_idx, val_idx in skf.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])
            y_pred = model.predict_proba(X_val)[:, 1]
            scores.append(roc_auc_score(y_val, y_pred))

        return np.mean(scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return study.best_params


def optimize_lgbm_regressor(X, y, n_trials=50, cv_folds=5):
    """Optimize LightGBM regressor with Optuna."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 20, 200),
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1,
        }

        model = lgb.LGBMRegressor(**params)
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = []

        for train_idx, val_idx in kf.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])
            y_pred = model.predict(X_val)
            scores.append(r2_score(y_val, y_pred))

        return np.mean(scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return study.best_params


# =============================================================================
# Evaluation
# =============================================================================

def evaluate_classifier(y_true, y_pred_proba, threshold=0.5):
    """Evaluate binary classification model."""
    y_pred = (y_pred_proba >= threshold).astype(int)
    metrics = {
        'roc_auc': float(roc_auc_score(y_true, y_pred_proba)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'mcc': float(matthews_corrcoef(y_true, y_pred)),
    }
    return metrics


def evaluate_regressor(y_true, y_pred):
    """Evaluate regression model."""
    metrics = {
        'r2': float(r2_score(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred)),
    }
    return metrics


def get_feature_importance(model, feature_names, top_n=30):
    """Extract top feature importances."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        return []

    indices = np.argsort(importances)[-top_n:][::-1]
    return [(feature_names[i], float(importances[i])) for i in indices]


# =============================================================================
# Visualization
# =============================================================================

def plot_model_results(results, output_dir):
    """Generate summary plots for model results."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Classification comparison
    clf_results = {k: v for k, v in results.items() if v.get('task_type') == 'classification'}
    if clf_results:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # ROC AUC comparison
        endpoints = []
        xgb_aucs = []
        lgbm_aucs = []
        for endpoint, data in clf_results.items():
            endpoints.append(endpoint.replace('_', ' ').title())
            for model_res in data.get('models', []):
                if model_res['model_name'] == 'XGBoost':
                    xgb_aucs.append(model_res['metrics']['roc_auc'])
                elif model_res['model_name'] == 'LightGBM':
                    lgbm_aucs.append(model_res['metrics']['roc_auc'])

        if endpoints and xgb_aucs and lgbm_aucs:
            x = np.arange(len(endpoints))
            width = 0.35
            axes[0].bar(x - width/2, xgb_aucs, width, label='XGBoost', color='#2196F3')
            axes[0].bar(x + width/2, lgbm_aucs, width, label='LightGBM', color='#4CAF50')
            axes[0].set_ylabel('ROC AUC')
            axes[0].set_title('Classification: ROC AUC by Endpoint')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(endpoints, rotation=30, ha='right')
            axes[0].legend()
            axes[0].set_ylim(0.5, 1.0)
            axes[0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)

        # MCC comparison
        xgb_mccs = []
        lgbm_mccs = []
        for endpoint, data in clf_results.items():
            for model_res in data.get('models', []):
                if model_res['model_name'] == 'XGBoost':
                    xgb_mccs.append(model_res['metrics']['mcc'])
                elif model_res['model_name'] == 'LightGBM':
                    lgbm_mccs.append(model_res['metrics']['mcc'])

        if endpoints and xgb_mccs and lgbm_mccs:
            axes[1].bar(x - width/2, xgb_mccs, width, label='XGBoost', color='#2196F3')
            axes[1].bar(x + width/2, lgbm_mccs, width, label='LightGBM', color='#4CAF50')
            axes[1].set_ylabel('MCC')
            axes[1].set_title('Classification: MCC by Endpoint')
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(endpoints, rotation=30, ha='right')
            axes[1].legend()

        plt.tight_layout()
        plt.savefig(output_dir / 'classification_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved classification comparison plot")

    # Regression comparison
    reg_results = {k: v for k, v in results.items() if v.get('task_type') == 'regression'}
    if reg_results:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        endpoints = []
        xgb_r2 = []
        lgbm_r2 = []
        for endpoint, data in reg_results.items():
            endpoints.append(endpoint.replace('_', ' ').title())
            for model_res in data.get('models', []):
                if model_res['model_name'] == 'XGBoost':
                    xgb_r2.append(model_res['metrics']['r2'])
                elif model_res['model_name'] == 'LightGBM':
                    lgbm_r2.append(model_res['metrics']['r2'])

        if endpoints and xgb_r2 and lgbm_r2:
            x = np.arange(len(endpoints))
            width = 0.35
            axes[0].bar(x - width/2, xgb_r2, width, label='XGBoost', color='#2196F3')
            axes[0].bar(x + width/2, lgbm_r2, width, label='LightGBM', color='#4CAF50')
            axes[0].set_ylabel('R²')
            axes[0].set_title('Regression: R² by Endpoint')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(endpoints, rotation=30, ha='right')
            axes[0].legend()

        xgb_rmse = []
        lgbm_rmse = []
        for endpoint, data in reg_results.items():
            for model_res in data.get('models', []):
                if model_res['model_name'] == 'XGBoost':
                    xgb_rmse.append(model_res['metrics']['rmse'])
                elif model_res['model_name'] == 'LightGBM':
                    lgbm_rmse.append(model_res['metrics']['rmse'])

        if endpoints and xgb_rmse and lgbm_rmse:
            axes[1].bar(x - width/2, xgb_rmse, width, label='XGBoost', color='#2196F3')
            axes[1].bar(x + width/2, lgbm_rmse, width, label='LightGBM', color='#4CAF50')
            axes[1].set_ylabel('RMSE')
            axes[1].set_title('Regression: RMSE by Endpoint')
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(endpoints, rotation=30, ha='right')
            axes[1].legend()

        plt.tight_layout()
        plt.savefig(output_dir / 'regression_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved regression comparison plot")


def plot_predictions(y_true, y_pred, endpoint_name, model_name, output_dir, task_type='regression'):
    """Plot predicted vs actual values."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))

    if task_type == 'regression':
        ax.scatter(y_true, y_pred, alpha=0.3, s=10, color='#2196F3')
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        ax.set_title(f'{endpoint_name} - {model_name}\nR²={r2:.3f}, RMSE={rmse:.3f}')
    else:
        from sklearn.metrics import RocCurveDisplay
        RocCurveDisplay.from_predictions(y_true, y_pred, ax=ax)
        auc = roc_auc_score(y_true, y_pred)
        ax.set_title(f'{endpoint_name} - {model_name}\nROC AUC={auc:.3f}')

    plt.tight_layout()
    fname = f'{endpoint_name}_{model_name.lower().replace(" ", "_")}_{"scatter" if task_type == "regression" else "roc"}.png'
    plt.savefig(output_dir / fname, dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# Training Pipeline
# =============================================================================

def train_classification_endpoint(name, df, smiles_col, value_col, n_optuna_trials=30):
    """Train classification models for a binary endpoint."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Training CLASSIFICATION models: {name}")
    logger.info(f"{'='*60}")

    df_clean = df[[smiles_col, value_col]].dropna().copy()
    df_clean[value_col] = df_clean[value_col].astype(int)
    df_clean = df_clean.reset_index(drop=True)

    logger.info(f"  Dataset: {len(df_clean)} molecules")
    logger.info(f"  Class balance: {df_clean[value_col].value_counts().to_dict()}")

    X, feature_names, valid_idx = prepare_features(df_clean, smiles_col)
    y = df_clean.iloc[valid_idx][value_col].values

    results = {'task_type': 'classification', 'n_molecules': len(y),
               'class_balance': {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
               'models': []}

    # XGBoost
    logger.info(f"  Optimizing XGBoost ({n_optuna_trials} trials)...")
    best_params = optimize_xgb_classifier(X, y, n_trials=n_optuna_trials)
    best_params.update({'tree_method': 'hist', 'random_state': 42, 'n_jobs': -1, 'eval_metric': 'logloss'})

    model_xgb = xgb.XGBClassifier(**best_params)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_xgb = cross_val_predict(model_xgb, X, y, cv=skf, method='predict_proba')[:, 1]

    metrics_xgb = evaluate_classifier(y, y_pred_xgb)
    logger.info(f"  XGBoost: AUC={metrics_xgb['roc_auc']:.4f}, MCC={metrics_xgb['mcc']:.4f}")

    # Train final model on all data
    model_xgb.fit(X, y)
    importance_xgb = get_feature_importance(model_xgb, feature_names)

    results['models'].append({
        'model_name': 'XGBoost',
        'metrics': metrics_xgb,
        'best_params': {k: v for k, v in best_params.items() if k not in ['n_jobs', 'tree_method']},
        'top_features': importance_xgb[:15],
    })

    # Save model
    with open(MODEL_DIR / f'{name}_xgboost.pkl', 'wb') as f:
        pickle.dump({'model': model_xgb, 'feature_names': feature_names, 'params': best_params}, f)

    # Plot
    plot_predictions(y, y_pred_xgb, name, 'XGBoost', RESULTS_DIR, 'classification')

    # LightGBM
    logger.info(f"  Optimizing LightGBM ({n_optuna_trials} trials)...")
    best_params_lgbm = optimize_lgbm_classifier(X, y, n_trials=n_optuna_trials)
    best_params_lgbm.update({'random_state': 42, 'n_jobs': -1, 'verbose': -1})

    model_lgbm = lgb.LGBMClassifier(**best_params_lgbm)
    y_pred_lgbm = cross_val_predict(model_lgbm, X, y, cv=skf, method='predict_proba')[:, 1]

    metrics_lgbm = evaluate_classifier(y, y_pred_lgbm)
    logger.info(f"  LightGBM: AUC={metrics_lgbm['roc_auc']:.4f}, MCC={metrics_lgbm['mcc']:.4f}")

    model_lgbm.fit(X, y)
    importance_lgbm = get_feature_importance(model_lgbm, feature_names)

    results['models'].append({
        'model_name': 'LightGBM',
        'metrics': metrics_lgbm,
        'best_params': {k: v for k, v in best_params_lgbm.items() if k not in ['n_jobs', 'verbose']},
        'top_features': importance_lgbm[:15],
    })

    with open(MODEL_DIR / f'{name}_lightgbm.pkl', 'wb') as f:
        pickle.dump({'model': model_lgbm, 'feature_names': feature_names, 'params': best_params_lgbm}, f)

    plot_predictions(y, y_pred_lgbm, name, 'LightGBM', RESULTS_DIR, 'classification')

    # Best model
    best_model = 'XGBoost' if metrics_xgb['roc_auc'] >= metrics_lgbm['roc_auc'] else 'LightGBM'
    results['best_model'] = best_model
    logger.info(f"  Best model: {best_model}")

    return results


def train_regression_endpoint(name, df, smiles_col, value_col, n_optuna_trials=30):
    """Train regression models for a continuous endpoint."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Training REGRESSION models: {name}")
    logger.info(f"{'='*60}")

    df_clean = df[[smiles_col, value_col]].dropna().copy()
    df_clean = df_clean[np.isfinite(df_clean[value_col])]
    df_clean = df_clean.reset_index(drop=True)

    logger.info(f"  Dataset: {len(df_clean)} molecules")
    logger.info(f"  Value range: [{df_clean[value_col].min():.2f}, {df_clean[value_col].max():.2f}]")
    logger.info(f"  Mean: {df_clean[value_col].mean():.2f}, Std: {df_clean[value_col].std():.2f}")

    X, feature_names, valid_idx = prepare_features(df_clean, smiles_col)
    y = df_clean.iloc[valid_idx][value_col].values

    results = {'task_type': 'regression', 'n_molecules': len(y),
               'value_stats': {'mean': float(np.mean(y)), 'std': float(np.std(y)),
                              'min': float(np.min(y)), 'max': float(np.max(y))},
               'models': []}

    # XGBoost
    logger.info(f"  Optimizing XGBoost ({n_optuna_trials} trials)...")
    best_params = optimize_xgb_regressor(X, y, n_trials=n_optuna_trials)
    best_params.update({'tree_method': 'hist', 'random_state': 42, 'n_jobs': -1})

    model_xgb = xgb.XGBRegressor(**best_params)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_xgb = cross_val_predict(model_xgb, X, y, cv=kf)

    metrics_xgb = evaluate_regressor(y, y_pred_xgb)
    logger.info(f"  XGBoost: R²={metrics_xgb['r2']:.4f}, RMSE={metrics_xgb['rmse']:.4f}")

    model_xgb.fit(X, y)
    importance_xgb = get_feature_importance(model_xgb, feature_names)

    results['models'].append({
        'model_name': 'XGBoost',
        'metrics': metrics_xgb,
        'best_params': {k: v for k, v in best_params.items() if k not in ['n_jobs', 'tree_method']},
        'top_features': importance_xgb[:15],
    })

    with open(MODEL_DIR / f'{name}_xgboost.pkl', 'wb') as f:
        pickle.dump({'model': model_xgb, 'feature_names': feature_names, 'params': best_params}, f)

    plot_predictions(y, y_pred_xgb, name, 'XGBoost', RESULTS_DIR, 'regression')

    # LightGBM
    logger.info(f"  Optimizing LightGBM ({n_optuna_trials} trials)...")
    best_params_lgbm = optimize_lgbm_regressor(X, y, n_trials=n_optuna_trials)
    best_params_lgbm.update({'random_state': 42, 'n_jobs': -1, 'verbose': -1})

    model_lgbm = lgb.LGBMRegressor(**best_params_lgbm)
    y_pred_lgbm = cross_val_predict(model_lgbm, X, y, cv=kf)

    metrics_lgbm = evaluate_regressor(y, y_pred_lgbm)
    logger.info(f"  LightGBM: R²={metrics_lgbm['r2']:.4f}, RMSE={metrics_lgbm['rmse']:.4f}")

    model_lgbm.fit(X, y)
    importance_lgbm = get_feature_importance(model_lgbm, feature_names)

    results['models'].append({
        'model_name': 'LightGBM',
        'metrics': metrics_lgbm,
        'best_params': {k: v for k, v in best_params_lgbm.items() if k not in ['n_jobs', 'verbose']},
        'top_features': importance_lgbm[:15],
    })

    with open(MODEL_DIR / f'{name}_lightgbm.pkl', 'wb') as f:
        pickle.dump({'model': model_lgbm, 'feature_names': feature_names, 'params': best_params_lgbm}, f)

    plot_predictions(y, y_pred_lgbm, name, 'LightGBM', RESULTS_DIR, 'regression')

    best_model = 'XGBoost' if metrics_xgb['r2'] >= metrics_lgbm['r2'] else 'LightGBM'
    results['best_model'] = best_model
    logger.info(f"  Best model: {best_model}")

    return results


# =============================================================================
# Main
# =============================================================================

def main():
    logger.info("Building ADME prediction models")
    logger.info(f"Processed data: {PROCESSED_DIR}")
    logger.info(f"Models dir: {MODEL_DIR}")
    logger.info(f"Results dir: {RESULTS_DIR}")

    # Load existing results to resume from crash
    results_file = RESULTS_DIR / 'model_results.json'
    if results_file.exists():
        with open(results_file) as f:
            all_results = json.load(f)
        logger.info(f"Loaded existing results for {len(all_results)} endpoints: {list(all_results.keys())}")
    else:
        all_results = {}
    n_trials = 40  # Optuna trials per model

    def save_intermediate():
        """Save results after each endpoint to avoid data loss on crash."""
        with open(RESULTS_DIR / 'model_results.json', 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"  Saved intermediate results ({len(all_results)} endpoints)")

    def should_skip(name):
        """Skip endpoint if already trained."""
        if name in all_results:
            logger.info(f"  Skipping {name} (already trained)")
            return True
        return False

    # =========================================================================
    # 1. CYP3A4 Binary Classification
    # =========================================================================
    cyp_binary_file = PROCESSED_DIR / "cyp3a4_binary.csv"
    if cyp_binary_file.exists() and not should_skip('cyp3a4_binary'):
        df = pd.read_csv(cyp_binary_file)
        if 'inhibitor' in df.columns and len(df) > 100:
            all_results['cyp3a4_binary'] = train_classification_endpoint(
                'cyp3a4_binary', df, 'canonical_smiles', 'inhibitor', n_trials)
            save_intermediate()

    # =========================================================================
    # 2. CYP3A4 pIC50 Regression
    # =========================================================================
    cyp_quant_file = PROCESSED_DIR / "cyp3a4_quantitative.csv"
    if cyp_quant_file.exists() and not should_skip('cyp3a4_pic50'):
        df = pd.read_csv(cyp_quant_file)
        if 'pvalue' in df.columns and len(df) > 100:
            all_results['cyp3a4_pic50'] = train_regression_endpoint(
                'cyp3a4_pic50', df, 'canonical_smiles', 'pvalue', n_trials)
            save_intermediate()

    # =========================================================================
    # 3. CYP Panel Binary (CYP1A2, CYP2C9, CYP2C19, CYP2D6)
    # =========================================================================
    panel_file = PROCESSED_DIR / "cyp_panel_all.csv"
    if panel_file.exists():
        panel_df = pd.read_csv(panel_file)
        for cyp in panel_df.get('cyp_isoform', pd.Series()).unique():
            subset = panel_df[panel_df['cyp_isoform'] == cyp]
            binary_subset = subset[subset['value_type'] == 'binary_inhibition']
            if len(binary_subset) > 100:
                cyp_key = cyp.lower().replace(' ', '')
                if not should_skip(f'{cyp_key}_binary'):
                    all_results[f'{cyp_key}_binary'] = train_classification_endpoint(
                        f'{cyp_key}_binary', binary_subset, 'canonical_smiles', 'value', n_trials)
                    save_intermediate()

    # =========================================================================
    # 3b. CYP Panel pIC50 Regression (CYP2C9, CYP2C19, CYP2D6)
    # =========================================================================
    for cyp_iso in ['cyp2c9', 'cyp2c19', 'cyp2d6']:
        cyp_file = PROCESSED_DIR / f"cyp_{cyp_iso}_all.csv"
        if not cyp_file.exists():
            continue
        cyp_df = pd.read_csv(cyp_file)
        ic50_data = cyp_df[cyp_df['value_type'] == 'IC50'].copy()
        ic50_data = ic50_data[(ic50_data['value'] >= 1) & (ic50_data['value'] <= 100000)]
        if len(ic50_data) < 200:
            continue
        ic50_data['pIC50'] = 9 - np.log10(ic50_data['value'])
        ic50_agg = ic50_data.groupby('canonical_smiles')['pIC50'].median().reset_index()
        if not should_skip(f'{cyp_iso}_pic50'):
            all_results[f'{cyp_iso}_pic50'] = train_regression_endpoint(
                f'{cyp_iso}_pic50', ic50_agg, 'canonical_smiles', 'pIC50', n_trials)
            save_intermediate()

    # =========================================================================
    # 4. Microsomal CLint Regression
    # =========================================================================
    micro_file = PROCESSED_DIR / "microsomal_human.csv"
    if not micro_file.exists():
        micro_file = PROCESSED_DIR / "microsomal_all.csv"

    if micro_file.exists():
        df = pd.read_csv(micro_file)

        # CLint regression
        clint = df[df['value_type'] == 'CLint'].copy()
        clint = clint[clint['value'].notna() & (clint['value'] > 0)]
        if len(clint) > 100 and not should_skip('microsomal_clint'):
            clint['log_clint'] = np.log10(clint['value'])
            all_results['microsomal_clint'] = train_regression_endpoint(
                'microsomal_clint', clint, 'canonical_smiles', 'log_clint', n_trials)
            save_intermediate()

        # HLM binary classification
        hlm = df[df['value_type'] == 'stability_binary']
        hlm_human = hlm[hlm['species'] == 'human']
        if len(hlm_human) > 100 and not should_skip('hlm_binary'):
            all_results['hlm_binary'] = train_classification_endpoint(
                'hlm_binary', hlm_human, 'canonical_smiles', 'value', n_trials)
            save_intermediate()

    # =========================================================================
    # 5. Hepatocyte CLint Regression
    # =========================================================================
    hepato_file = PROCESSED_DIR / "hepatocyte_human.csv"
    if not hepato_file.exists():
        hepato_file = PROCESSED_DIR / "hepatocyte_all.csv"

    if hepato_file.exists():
        df = pd.read_csv(hepato_file)
        clint = df[df['value_type'] == 'CLint'].copy()
        clint = clint[clint['value'].notna() & (clint['value'] > 0)]
        if len(clint) > 100 and not should_skip('hepatocyte_clint'):
            clint['log_clint'] = np.log10(clint['value'])
            all_results['hepatocyte_clint'] = train_regression_endpoint(
                'hepatocyte_clint', clint, 'canonical_smiles', 'log_clint', n_trials)
            save_intermediate()

    # =========================================================================
    # Summary
    # =========================================================================
    logger.info("\n" + "="*70)
    logger.info("MODEL TRAINING SUMMARY")
    logger.info("="*70)

    for endpoint, res in all_results.items():
        logger.info(f"\n{endpoint} ({res['task_type']}, n={res['n_molecules']}):")
        for m in res['models']:
            if res['task_type'] == 'classification':
                logger.info(f"  {m['model_name']:>12s}: AUC={m['metrics']['roc_auc']:.4f}  "
                           f"MCC={m['metrics']['mcc']:.4f}  F1={m['metrics']['f1']:.4f}")
            else:
                logger.info(f"  {m['model_name']:>12s}: R²={m['metrics']['r2']:.4f}  "
                           f"RMSE={m['metrics']['rmse']:.4f}  MAE={m['metrics']['mae']:.4f}")
        logger.info(f"  Best: {res['best_model']}")

    # Save all results
    with open(RESULTS_DIR / 'model_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    # Generate comparison plots
    plot_model_results(all_results, RESULTS_DIR)

    # Generate text report
    generate_model_report(all_results)

    logger.info(f"\nAll results saved to {RESULTS_DIR}")
    logger.info("Done!")


def generate_model_report(results):
    """Generate a text report of model results."""
    lines = []
    lines.append("=" * 70)
    lines.append("ADME PREDICTION MODEL REPORT")
    lines.append("=" * 70)
    lines.append("")
    lines.append("Features: Morgan fingerprints (2048-bit, radius 2) + RDKit 2D descriptors + MACCS keys")
    lines.append("Optimization: Optuna Bayesian hyperparameter optimization")
    lines.append("Validation: 5-fold cross-validation")
    lines.append("")

    for endpoint, res in results.items():
        lines.append("-" * 50)
        lines.append(f"Endpoint: {endpoint}")
        lines.append(f"Task: {res['task_type']}")
        lines.append(f"Molecules: {res['n_molecules']}")

        if res['task_type'] == 'classification':
            lines.append(f"Class balance: {res.get('class_balance', 'N/A')}")
        elif 'value_stats' in res:
            stats = res['value_stats']
            lines.append(f"Value range: [{stats['min']:.2f}, {stats['max']:.2f}]")
            lines.append(f"Mean +/- Std: {stats['mean']:.2f} +/- {stats['std']:.2f}")

        lines.append("")
        for m in res['models']:
            lines.append(f"  {m['model_name']}:")
            for k, v in m['metrics'].items():
                lines.append(f"    {k}: {v:.4f}")
            lines.append(f"    Top features:")
            for feat, imp in m.get('top_features', [])[:10]:
                lines.append(f"      {feat}: {imp:.4f}")
            lines.append("")

        lines.append(f"  >>> Best model: {res['best_model']}")
        lines.append("")

    report_path = RESULTS_DIR / 'model_report.txt'
    with open(report_path, 'w') as f:
        f.write('\n'.join(lines))
    logger.info(f"Model report saved to {report_path}")


if __name__ == '__main__':
    main()
