"""
DSSA 实验完整代码 (v9 - 子空间级联学习 DSSA-S)
Domain-Semantic Subspace Stacking for Financial Fraud Detection

核心方法 DSSA-S:
1. 按语义子空间生成异常分数（特征增强）
2. 在每个子空间上训练独立的 XGBoost 分类器，输出欺诈概率（第一层）
3. 将子空间预测概率 + 异常分数 + 原始特征输入最终 XGBoost（第二层）

使用方法：
1. pip install pandas numpy scikit-learn xgboost pyod shap matplotlib seaborn imbalanced-learn
2. 下载 train_transaction.csv 和 train_identity.csv 放到同一文件夹
3. python experiment_v9.py
4. 结果保存到 results/
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pyod.models.iforest import IForest
from pyod.models.lof import LOF
from pyod.models.ecod import ECOD
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
print(f"结果将保存到: {RESULTS_DIR}")


# ============================================================
# 数据加载与采样
# ============================================================
def load_ieee_cis(transaction_path, identity_path):
    print("正在加载 IEEE-CIS 数据集...")
    df_trans = pd.read_csv(transaction_path)
    print(f"  Transaction 表: {df_trans.shape[0]} 行, {df_trans.shape[1]} 列")
    df_id = pd.read_csv(identity_path)
    print(f"  Identity 表: {df_id.shape[0]} 行, {df_id.shape[1]} 列")
    df = df_trans.merge(df_id, on='TransactionID', how='left')
    print(f"  合并后: {df.shape[0]} 行, {df.shape[1]} 列")
    print(f"  欺诈比例: {df['isFraud'].mean()*100:.2f}%")
    return df


def stratified_sample(df, max_samples=100000, label_col='isFraud', seed=42):
    if len(df) <= max_samples:
        return df
    print(f"\n数据量较大 ({len(df)}), 分层采样 {max_samples} 条...")
    np.random.seed(seed)
    fraud_idx = np.where(df[label_col].values == 1)[0]
    normal_idx = np.where(df[label_col].values == 0)[0]
    fraud_ratio = len(fraud_idx) / len(df)
    n_fraud = int(max_samples * fraud_ratio)
    n_normal = max_samples - n_fraud
    selected = np.concatenate([
        np.random.choice(fraud_idx, min(n_fraud, len(fraud_idx)), replace=False),
        np.random.choice(normal_idx, n_normal, replace=False)
    ])
    df_sampled = df.iloc[selected].reset_index(drop=True)
    print(f"  采样后: {len(df_sampled)} 条, 欺诈比例: {df_sampled[label_col].mean()*100:.2f}%")
    return df_sampled


# ============================================================
# 预处理 + 子空间划分（V特征分配到子空间，与v5一致）
# ============================================================
def preprocess_ieee_cis(df):
    print("\n正在预处理 IEEE-CIS 数据...")
    y = df['isFraud'].values

    monetary_cols = ['TransactionAmt'] + [f'C{i}' for i in range(1, 15)] + \
        [f'V{i}' for i in range(1, 12)]
    monetary_cols = [c for c in monetary_cols if c in df.columns]

    temporal_cols = ['TransactionDT'] + [f'D{i}' for i in range(1, 16)] + \
        [f'V{i}' for i in range(53, 75)]
    temporal_cols = [c for c in temporal_cols if c in df.columns]

    identity_cols = [f'id_{i:02d}' for i in range(1, 39)] + [
        'DeviceType', 'DeviceInfo', 'P_emaildomain', 'R_emaildomain'
    ] + [f'V{i}' for i in range(75, 95)]
    identity_cols = [c for c in identity_cols if c in df.columns]

    behavioral_cols = ['ProductCD'] + \
        [f'card{i}' for i in range(1, 7)] + \
        ['addr1', 'addr2', 'dist1', 'dist2'] + \
        [f'M{i}' for i in range(1, 10)] + \
        [f'V{i}' for i in range(12, 53)] + \
        [f'V{i}' for i in range(95, 340)]
    behavioral_cols = [c for c in behavioral_cols if c in df.columns]

    all_feature_cols = list(set(monetary_cols + temporal_cols + identity_cols + behavioral_cols))

    print(f"  Monetary 子空间: {len(monetary_cols)} 个特征")
    print(f"  Temporal 子空间: {len(temporal_cols)} 个特征")
    print(f"  Identity 子空间: {len(identity_cols)} 个特征")
    print(f"  Behavioral 子空间: {len(behavioral_cols)} 个特征")
    print(f"  总特征数: {len(all_feature_cols)}")

    X = df[all_feature_cols].copy()
    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
    X = X.fillna(X.median())
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    subspaces = {
        'monetary': monetary_cols, 'temporal': temporal_cols,
        'identity': identity_cols, 'behavioral': behavioral_cols,
    }
    return X_scaled, y, subspaces


# ============================================================
# 异常检测器（并行优先，失败回退单线程）
# ============================================================
MAX_DETECTOR_SAMPLES = 100000  # 异常检测器最大训练样本数

def safe_fit_detector(det_name, det_fn_parallel, det_fn_single, X_train):
    # 数据量过大时子采样fit，避免内存溢出
    if X_train.shape[0] > MAX_DETECTOR_SAMPLES:
        np.random.seed(42)
        idx = np.random.choice(X_train.shape[0], MAX_DETECTOR_SAMPLES, replace=False)
        X_fit = X_train[idx]
        print(f"        {det_name}: 采样 {MAX_DETECTOR_SAMPLES}/{X_train.shape[0]} 样本用于fit")
    else:
        X_fit = X_train
    try:
        detector = det_fn_parallel()
        detector.fit(X_fit)
        return detector
    except Exception:
        print(f"        {det_name} 并行失败，回退单线程...")
        detector = det_fn_single()
        detector.fit(X_fit)
        return detector


DETECTOR_CONFIGS = [
    ('IF', lambda: IForest(n_estimators=100, random_state=42, n_jobs=-1),
           lambda: IForest(n_estimators=100, random_state=42, n_jobs=1)),
    ('LOF', lambda: LOF(n_neighbors=20, novelty=True, n_jobs=-1),
            lambda: LOF(n_neighbors=20, novelty=True, n_jobs=1)),
    ('ECOD', lambda: ECOD(n_jobs=-1), lambda: ECOD(n_jobs=1)),
]


def generate_anomaly_scores_train_test(X_train, X_test, subspaces, random_subspace=False):
    if random_subspace:
        all_cols = []
        for cols in subspaces.values():
            all_cols.extend(cols)
        np.random.shuffle(all_cols)
        sizes = [len(v) for v in subspaces.values()]
        keys = list(subspaces.keys())
        subspaces = {}
        idx = 0
        for i, k in enumerate(keys):
            subspaces[k] = all_cols[idx:idx+sizes[i]]
            idx += sizes[i]

    train_scores, test_scores = {}, {}
    for subspace_name, cols in subspaces.items():
        if len(cols) == 0:
            continue
        X_tr_sub = X_train[cols].values
        X_te_sub = X_test[cols].values
        for det_name, det_fn_p, det_fn_s in DETECTOR_CONFIGS:
            col_name = f"score_{subspace_name}_{det_name}"
            print(f"      {col_name} ({len(cols)} 特征)")
            try:
                detector = safe_fit_detector(det_name, det_fn_p, det_fn_s, X_tr_sub)
                # 如果做了子采样，decision_scores_长度不匹配，需重新打分
                if len(detector.decision_scores_) != X_tr_sub.shape[0]:
                    train_scores[col_name] = detector.decision_function(X_tr_sub)
                else:
                    train_scores[col_name] = detector.decision_scores_
                test_scores[col_name] = detector.decision_function(X_te_sub)
            except Exception as e:
                print(f"      警告: {col_name} 彻底失败 ({e}), 用0填充")
                train_scores[col_name] = np.zeros(X_tr_sub.shape[0])
                test_scores[col_name] = np.zeros(X_te_sub.shape[0])
    return pd.DataFrame(train_scores), pd.DataFrame(test_scores)


def generate_fullspace_scores_train_test(X_train, X_test, subspaces):
    all_sub_cols = list(set(c for cols in subspaces.values() for c in cols))
    X_tr_vals = X_train[all_sub_cols].values
    X_te_vals = X_test[all_sub_cols].values
    train_scores, test_scores = {}, {}
    for det_name, det_fn_p, det_fn_s in DETECTOR_CONFIGS:
        col_name = f"score_full_{det_name}"
        print(f"      {col_name} (全部 {len(all_sub_cols)} 特征)")
        try:
            detector = safe_fit_detector(det_name, det_fn_p, det_fn_s, X_tr_vals)
            if len(detector.decision_scores_) != X_tr_vals.shape[0]:
                train_scores[col_name] = detector.decision_function(X_tr_vals)
            else:
                train_scores[col_name] = detector.decision_scores_
            test_scores[col_name] = detector.decision_function(X_te_vals)
        except Exception as e:
            print(f"      警告: {col_name} 彻底失败 ({e})")
            train_scores[col_name] = np.zeros(X_tr_vals.shape[0])
            test_scores[col_name] = np.zeros(X_te_vals.shape[0])
    return pd.DataFrame(train_scores), pd.DataFrame(test_scores)


# ============================================================
# 核心创新：子空间级联学习 (Subspace Stacking)
# ============================================================
def subspace_stacking(X_train, y_train, X_test, subspaces, n_inner_folds=3):
    """
    第一层：在每个语义子空间上训练独立的 XGBoost 分类器。
    使用内层交叉验证生成训练集的 OOF 预测，避免过拟合。

    返回：
    - train_meta: 训练集上的 4 个子空间预测概率 (n_train, 4)
    - test_meta: 测试集上的 4 个子空间预测概率 (n_test, 4)
    - subspace_models: 每个子空间的模型列表（用于消融）
    """
    train_meta = np.zeros((X_train.shape[0], len(subspaces)))
    test_meta = np.zeros((X_test.shape[0], len(subspaces)))
    subspace_models = {}

    scale = np.sum(y_train == 0) / max(np.sum(y_train == 1), 1)

    for s_idx, (subspace_name, cols) in enumerate(subspaces.items()):
        if len(cols) == 0:
            continue
        print(f"      子空间 {subspace_name} ({len(cols)} 特征) 级联训练...")

        X_tr_sub = X_train[cols].values
        X_te_sub = X_test[cols].values

        # 内层 CV 生成 OOF 预测
        inner_skf = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=42)
        oof_pred = np.zeros(X_tr_sub.shape[0])
        test_preds = np.zeros(X_te_sub.shape[0])
        fold_models = []

        for inner_fold, (tr_idx, val_idx) in enumerate(inner_skf.split(X_tr_sub, y_train)):
            model = xgb.XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                scale_pos_weight=scale, eval_metric='auc',
                random_state=42, n_jobs=-1, use_label_encoder=False,
                subsample=0.8, colsample_bytree=0.8,
            )
            model.fit(X_tr_sub[tr_idx], y_train[tr_idx], verbose=False)
            oof_pred[val_idx] = model.predict_proba(X_tr_sub[val_idx])[:, 1]
            test_preds += model.predict_proba(X_te_sub)[:, 1] / n_inner_folds
            fold_models.append(model)

        train_meta[:, s_idx] = oof_pred
        test_meta[:, s_idx] = test_preds
        subspace_models[subspace_name] = fold_models

        # 子空间 AUC
        sub_auc = roc_auc_score(y_train, oof_pred)
        print(f"        {subspace_name} OOF AUC: {sub_auc:.4f}")

    meta_cols = [f"stack_{name}" for name in subspaces.keys()]
    return (pd.DataFrame(train_meta, columns=meta_cols),
            pd.DataFrame(test_meta, columns=meta_cols),
            subspace_models)


# ============================================================
# 训练与评估
# ============================================================
def train_and_evaluate(X_train, y_train, X_test, y_test, method_name="", sample_weight=None):
    scale = np.sum(y_train == 0) / max(np.sum(y_train == 1), 1)
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=scale, eval_metric='auc',
        random_state=42, n_jobs=-1, use_label_encoder=False,
    )
    model.fit(X_train, y_train, sample_weight=sample_weight, verbose=False)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        'Method': method_name,
        'AUC-ROC': roc_auc_score(y_test, y_prob),
        'F1': f1_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
    }, model


def evaluate_standalone_detector(X_train, X_test, y_test, det_name, det_fn_p, det_fn_s):
    try:
        detector = safe_fit_detector(det_name, det_fn_p, det_fn_s, X_train)
        scores = detector.decision_function(X_test)
    except Exception:
        return None
    auc = roc_auc_score(y_test, scores)
    y_pred = (scores > np.median(scores)).astype(int)
    return {
        'Method': f'{det_name} (standalone)', 'AUC-ROC': auc,
        'F1': f1_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred),
    }


# ============================================================
# 运行全部实验
# ============================================================
def run_all_experiments(X, y, subspaces, dataset_name):
    print("\n" + "="*60)
    print(f"开始实验: {dataset_name}")
    print("="*60)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_results = []
    all_sub_cols = list(set(c for cols in subspaces.values() for c in cols))

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X.values, y)):
        print(f"\n{'='*40}\n  第 {fold_idx+1}/5 折\n{'='*40}")
        X_train = X.iloc[train_idx].reset_index(drop=True)
        X_test = X.iloc[test_idx].reset_index(drop=True)
        y_train, y_test = y[train_idx], y[test_idx]

        # --- 生成异常分数 ---
        print("    生成 DSSA 子空间异常分数...")
        t0 = time.time()
        dssa_train, dssa_test = generate_anomaly_scores_train_test(X_train, X_test, subspaces)
        print(f"    DSSA 异常分数耗时: {time.time()-t0:.1f}秒")

        print("    生成 DSSA-Random 随机分组异常分数...")
        random_train, random_test = generate_anomaly_scores_train_test(X_train, X_test, subspaces, random_subspace=True)

        print("    生成 XGBOD 全空间异常分数...")
        full_train, full_test = generate_fullspace_scores_train_test(X_train, X_test, subspaces)

        # --- 子空间级联学习（第一层）---
        print("    子空间级联学习（第一层）...")
        t0 = time.time()
        stack_train, stack_test, stack_models = subspace_stacking(
            X_train, y_train, X_test, subspaces, n_inner_folds=3
        )
        print(f"    级联学习耗时: {time.time()-t0:.1f}秒")

        # --- 构建特征集 ---
        X_tr_orig = X_train.values
        X_te_orig = X_test.values

        # DSSA: 原始特征 + 子空间异常分数
        X_tr_dssa = np.hstack([X_tr_orig, dssa_train.values])
        X_te_dssa = np.hstack([X_te_orig, dssa_test.values])

        # DSSA-Random: 原始特征 + 随机分组异常分数
        X_tr_random = np.hstack([X_tr_orig, random_train.values])
        X_te_random = np.hstack([X_te_orig, random_test.values])

        # XGBOD: 原始特征 + 全空间异常分数
        X_tr_xgbod = np.hstack([X_tr_orig, full_train.values])
        X_te_xgbod = np.hstack([X_te_orig, full_test.values])

        # DSSA-S ★: 原始特征 + 子空间异常分数 + 子空间预测概率
        X_tr_dssa_s = np.hstack([X_tr_orig, dssa_train.values, stack_train.values])
        X_te_dssa_s = np.hstack([X_te_orig, dssa_test.values, stack_test.values])

        # === 基线方法 ===

        # 方法1: XGBoost（原始特征）
        m, _ = train_and_evaluate(X_tr_orig, y_train, X_te_orig, y_test, 'XGBoost')
        m['Fold'] = fold_idx + 1; all_results.append(m)
        print(f"    XGBoost: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

        # 方法2: SMOTE+XGBoost
        try:
            X_s, y_s = SMOTE(random_state=42).fit_resample(X_tr_orig, y_train)
            m, _ = train_and_evaluate(X_s, y_s, X_te_orig, y_test, 'SMOTE+XGBoost')
        except Exception as e:
            print(f"    SMOTE 失败 ({e})")
            m = {'Method': 'SMOTE+XGBoost', 'AUC-ROC': 0, 'F1': 0, 'Precision': 0, 'Recall': 0}
        m['Fold'] = fold_idx + 1; all_results.append(m)
        print(f"    SMOTE+XGBoost: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

        # 方法3: XGBOD（全空间异常分数）
        m, _ = train_and_evaluate(X_tr_xgbod, y_train, X_te_xgbod, y_test, 'XGBOD')
        m['Fold'] = fold_idx + 1; all_results.append(m)
        print(f"    XGBOD: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

        # 方法3.5: SMOTE+XGBOD
        try:
            X_s, y_s = SMOTE(random_state=42).fit_resample(X_tr_xgbod, y_train)
            m, _ = train_and_evaluate(X_s, y_s, X_te_xgbod, y_test, 'SMOTE+XGBOD')
        except Exception as e:
            print(f"    SMOTE+XGBOD 失败 ({e})")
            m = {'Method': 'SMOTE+XGBOD', 'AUC-ROC': 0, 'F1': 0, 'Precision': 0, 'Recall': 0}
        m['Fold'] = fold_idx + 1; all_results.append(m)
        print(f"    SMOTE+XGBOD: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

        # 方法4: DSSA-Random（随机分组）
        m, _ = train_and_evaluate(X_tr_random, y_train, X_te_random, y_test, 'DSSA-Random')
        m['Fold'] = fold_idx + 1; all_results.append(m)
        print(f"    DSSA-Random: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

        # 方法5: DSSA（语义分组，只有异常分数）
        m, dssa_model = train_and_evaluate(X_tr_dssa, y_train, X_te_dssa, y_test, 'DSSA')
        m['Fold'] = fold_idx + 1; all_results.append(m)
        print(f"    DSSA: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

        # 方法5.5: DSSA+SMOTE
        try:
            X_s, y_s = SMOTE(random_state=42).fit_resample(X_tr_dssa, y_train)
            m, _ = train_and_evaluate(X_s, y_s, X_te_dssa, y_test, 'DSSA+SMOTE')
        except Exception as e:
            print(f"    DSSA+SMOTE 失败 ({e})")
            m = {'Method': 'DSSA+SMOTE', 'AUC-ROC': 0, 'F1': 0, 'Precision': 0, 'Recall': 0}
        m['Fold'] = fold_idx + 1; all_results.append(m)
        print(f"    DSSA+SMOTE: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

        # === 本文方法 ===

        # 方法6: DSSA-S ★（语义分组 + 异常分数 + 子空间级联预测）
        m, dssa_s_model = train_and_evaluate(
            X_tr_dssa_s, y_train, X_te_dssa_s, y_test, 'DSSA-S'
        )
        m['Fold'] = fold_idx + 1; all_results.append(m)
        print(f"    ★ DSSA-S: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

        # === standalone 基线 ===
        X_tr_sub = X_train[all_sub_cols].values
        X_te_sub = X_test[all_sub_cols].values
        for dn, dp, ds in DETECTOR_CONFIGS:
            r = evaluate_standalone_detector(X_tr_sub, X_te_sub, y_test, dn, dp, ds)
            if r:
                r['Fold'] = fold_idx + 1; all_results.append(r)
                print(f"    {dn} (standalone): AUC={r['AUC-ROC']:.4f}, F1={r['F1']:.4f}")

        # 最后一折保存用于消融和 SHAP
        if fold_idx == 4:
            last_fold_data = {
                'X_tr_orig': X_tr_orig, 'X_te_orig': X_te_orig,
                'X_tr_dssa': X_tr_dssa, 'X_te_dssa': X_te_dssa,
                'X_tr_dssa_s': X_tr_dssa_s, 'X_te_dssa_s': X_te_dssa_s,
                'y_train': y_train, 'y_test': y_test,
                'dssa_s_model': dssa_s_model,
                'dssa_train': dssa_train, 'dssa_test': dssa_test,
                'stack_train': stack_train, 'stack_test': stack_test,
                'feature_names': list(X.columns) + list(dssa_train.columns) + list(stack_train.columns),
                'score_col_names': dssa_train.columns.tolist(),
                'stack_col_names': stack_train.columns.tolist(),
            }

    results_df = pd.DataFrame(all_results)

    # --- 汇总 ---
    print("\n" + "="*60 + "\n实验结果汇总（5折平均）\n" + "="*60)
    method_order = ['XGBoost', 'SMOTE+XGBoost', 'IF (standalone)', 'LOF (standalone)',
                    'ECOD (standalone)', 'XGBOD', 'SMOTE+XGBOD', 'DSSA-Random',
                    'DSSA', 'DSSA+SMOTE', 'DSSA-S']
    for method in method_order:
        row = results_df[results_df['Method'] == method]
        if len(row) == 0:
            continue
        print(f"\n{method}:")
        print(f"  AUC-ROC:   {row['AUC-ROC'].mean():.4f} +/- {row['AUC-ROC'].std():.4f}")
        print(f"  F1-Score:  {row['F1'].mean():.4f} +/- {row['F1'].std():.4f}")
        print(f"  Precision: {row['Precision'].mean():.4f} +/- {row['Precision'].std():.4f}")
        print(f"  Recall:    {row['Recall'].mean():.4f} +/- {row['Recall'].std():.4f}")

    results_df.to_csv(os.path.join(RESULTS_DIR, f'{dataset_name}_results.csv'), index=False)

    # 汇总表
    summary_rows = []
    for method in method_order:
        row = results_df[results_df['Method'] == method]
        if len(row) == 0:
            continue
        summary_rows.append({
            'Method': method,
            'AUC-ROC': round(row['AUC-ROC'].mean(), 4),
            'F1': round(row['F1'].mean(), 4),
            'Precision': round(row['Precision'].mean(), 4),
            'Recall': round(row['Recall'].mean(), 4),
        })
    pd.DataFrame(summary_rows).to_csv(os.path.join(RESULTS_DIR, f'{dataset_name}_summary.csv'), index=False)

    # --- 消融实验 ---
    print("\n" + "="*60 + "\n消融实验\n" + "="*60)
    ablation_results = []
    lfd = last_fold_data

    # 完整 DSSA-S
    mf, _ = train_and_evaluate(lfd['X_tr_dssa_s'], lfd['y_train'], lfd['X_te_dssa_s'], lfd['y_test'], 'DSSA-S (full)')
    ablation_results.append(mf)
    print(f"  DSSA-S (full): AUC={mf['AUC-ROC']:.4f}, F1={mf['F1']:.4f}")

    # 去掉级联预测（= 普通 DSSA，只有异常分数）
    m_no_stack, _ = train_and_evaluate(lfd['X_tr_dssa'], lfd['y_train'], lfd['X_te_dssa'], lfd['y_test'], 'w/o stacking')
    ablation_results.append(m_no_stack)
    print(f"  w/o stacking (=DSSA): AUC={m_no_stack['AUC-ROC']:.4f}, F1={m_no_stack['F1']:.4f}")

    # 去掉异常分数（只有级联预测）
    X_tr_stack_only = np.hstack([lfd['X_tr_orig'], lfd['stack_train'].values])
    X_te_stack_only = np.hstack([lfd['X_te_orig'], lfd['stack_test'].values])
    m_no_scores, _ = train_and_evaluate(X_tr_stack_only, lfd['y_train'], X_te_stack_only, lfd['y_test'], 'w/o anomaly scores')
    ablation_results.append(m_no_scores)
    print(f"  w/o anomaly scores: AUC={m_no_scores['AUC-ROC']:.4f}, F1={m_no_scores['F1']:.4f}")

    # 去掉级联和异常分数（= 纯 XGBoost）
    m_base, _ = train_and_evaluate(lfd['X_tr_orig'], lfd['y_train'], lfd['X_te_orig'], lfd['y_test'], 'w/o all (=XGBoost)')
    ablation_results.append(m_base)
    print(f"  w/o all (=XGBoost): AUC={m_base['AUC-ROC']:.4f}, F1={m_base['F1']:.4f}")

    # 逐个移除子空间
    print("\n  逐个移除子空间:")
    for rm in subspaces.keys():
        keep_scores = [c for c in lfd['dssa_train'].columns if rm not in c]
        keep_stack = [c for c in lfd['stack_train'].columns if rm not in c]
        tr_p = np.hstack([lfd['X_tr_orig'], lfd['dssa_train'][keep_scores].values, lfd['stack_train'][keep_stack].values])
        te_p = np.hstack([lfd['X_te_orig'], lfd['dssa_test'][keep_scores].values, lfd['stack_test'][keep_stack].values])
        m, _ = train_and_evaluate(tr_p, lfd['y_train'], te_p, lfd['y_test'], f'w/o {rm}')
        ablation_results.append(m)
        print(f"    w/o {rm}: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

    # 逐个移除检测器
    print("\n  逐个移除检测器:")
    for rm in ['IF', 'LOF', 'ECOD']:
        keep = [c for c in lfd['dssa_train'].columns if rm not in c]
        tr_p = np.hstack([lfd['X_tr_orig'], lfd['dssa_train'][keep].values, lfd['stack_train'].values])
        te_p = np.hstack([lfd['X_te_orig'], lfd['dssa_test'][keep].values, lfd['stack_test'].values])
        m, _ = train_and_evaluate(tr_p, lfd['y_train'], te_p, lfd['y_test'], f'w/o {rm}')
        ablation_results.append(m)
        print(f"    w/o {rm}: AUC={m['AUC-ROC']:.4f}, F1={m['F1']:.4f}")

    pd.DataFrame(ablation_results).to_csv(os.path.join(RESULTS_DIR, f'{dataset_name}_ablation.csv'), index=False)

    # --- SHAP ---
    print("\n" + "="*60 + "\nSHAP 可解释性分析\n" + "="*60)
    run_shap_analysis(lfd['dssa_s_model'], lfd['X_te_dssa_s'], lfd['feature_names'],
                      lfd['score_col_names'], lfd['stack_col_names'], subspaces, dataset_name)

    return results_df, pd.DataFrame(ablation_results)


# ============================================================
# SHAP 分组分析
# ============================================================
def run_shap_analysis(model, X_test, feature_names, score_col_names, stack_col_names, subspaces, dataset_name):
    print("  正在计算 SHAP 值...")
    X_shap = X_test[:min(1000, X_test.shape[0])]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_shap)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_shap, feature_names=feature_names, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{dataset_name}_shap_summary.png'), dpi=150)
    plt.close()
    print("  SHAP summary plot 已保存")

    mean_shap = np.abs(shap_values).mean(axis=0)
    fi = dict(zip(feature_names, mean_shap))

    group_imp = {}
    for sn in subspaces.keys():
        # 异常分数贡献
        sc = [c for c in score_col_names if sn in c]
        score_imp = sum(fi.get(c, 0) for c in sc)
        # 级联预测贡献
        stk = [c for c in stack_col_names if sn in c]
        stack_imp = sum(fi.get(c, 0) for c in stk)
        group_imp[sn] = {'score': score_imp, 'stack': stack_imp, 'total': score_imp + stack_imp}
        print(f"  {sn}: 异常分数={score_imp:.4f}, 级联预测={stack_imp:.4f}, 合计={score_imp + stack_imp:.4f}")

    orig_imp = sum(v for k, v in fi.items() if k not in score_col_names and k not in stack_col_names)
    print(f"  原始特征总贡献: {orig_imp:.4f}")

    # 分组柱状图
    plt.figure(figsize=(10, 6))
    groups = list(subspaces.keys())
    score_vals = [group_imp[g]['score'] for g in groups]
    stack_vals = [group_imp[g]['stack'] for g in groups]
    x = np.arange(len(groups))
    width = 0.35
    bars1 = plt.bar(x - width/2, score_vals, width, label='Anomaly Scores', color='#3498db')
    bars2 = plt.bar(x + width/2, stack_vals, width, label='Stacking Predictions', color='#e74c3c')
    plt.ylabel('Mean |SHAP value|')
    plt.title('Subspace Contribution: Anomaly Scores vs Stacking Predictions')
    plt.xticks(x, groups, rotation=15)
    plt.legend()
    for bar in bars1:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{dataset_name}_shap_group.png'), dpi=150)
    plt.close()
    print("  SHAP 分组柱状图已保存")

    # 保存 CSV
    rows = []
    for g in groups:
        rows.append({'Subspace': g, 'Score_SHAP': group_imp[g]['score'],
                     'Stack_SHAP': group_imp[g]['stack'], 'Total_SHAP': group_imp[g]['total']})
    rows.append({'Subspace': 'original_features', 'Score_SHAP': 0, 'Stack_SHAP': 0, 'Total_SHAP': orig_imp})
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, f'{dataset_name}_shap_group.csv'), index=False)


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    print("="*60 + "\nDSSA-S 实验开始 (v9)\n" + "="*60)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    trans_path = os.path.join(script_dir, 'train_transaction.csv')
    id_path = os.path.join(script_dir, 'train_identity.csv')

    if os.path.exists(trans_path) and os.path.exists(id_path):
        df = load_ieee_cis(trans_path, id_path)
        # 全量数据，不采样
        # df = stratified_sample(df, max_samples=100000)
        X, y, subspaces = preprocess_ieee_cis(df)
        run_all_experiments(X, y, subspaces, 'IEEE-CIS')
    elif os.path.exists(trans_path):
        print("\n警告: 找到 train_transaction.csv 但缺少 train_identity.csv")
        print("下载地址: https://www.kaggle.com/c/ieee-fraud-detection/data")
    else:
        print("\n错误：找不到数据集文件！")
        print("下载地址: https://www.kaggle.com/c/ieee-fraud-detection/data")
        print("需要文件: train_transaction.csv 和 train_identity.csv")
    print("\n实验全部完成！")
