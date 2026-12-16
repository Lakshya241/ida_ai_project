"""AgriGuide AI: 70/30 ML + Reinforcement Learning (Test-Then-Train) Pipeline.

Implements:
1. Crop Recommendation Classification (22 crops, 70/30 Stratified + Contextual Bandit RL)
2. India District Crop Suitability (32 crops, 70/30 District-Grouped & Chronological RL)
3. India Crop Production & Yield Regression (Tonnes, 70/30 Leak-Free + RL Replay)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
)
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, KFold, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "clean data"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 3) -> float:
    top_k = np.argsort(probs, axis=1)[:, -k:]
    return float(np.mean([yt in row for yt, row in zip(y_true, top_k)]))


def out_of_fold_yield_prior(df_train: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Compute leak-free out-of-fold expected production = mean_train_yield * Area inside 70% train."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_yield = np.zeros(len(df_train), dtype=float)
    global_mean = float(df_train["Yield"].mean())

    for tr_i, val_i in kf.split(df_train):
        fold_tr = df_train.iloc[tr_i]
        fold_val = df_train.iloc[val_i]
        dcs = fold_tr.groupby("District_Crop_Season")["Yield"].mean()
        dc = fold_tr.groupby("District_Crop")["Yield"].mean()
        cr = fold_tr.groupby("Crop")["Yield"].mean()
        est = (
            fold_val["District_Crop_Season"].map(dcs)
            .fillna(fold_val["District_Crop"].map(dc))
            .fillna(fold_val["Crop"].map(cr))
            .fillna(global_mean)
            .to_numpy()
        )
        oof_yield[val_i] = est

    return oof_yield * df_train["Area"].to_numpy()


def run_crop_recommendation_task() -> dict:
    print("\n=== TASK 1: Crop Recommendation (70/30 Stratified + RL) ===", flush=True)
    df = pd.read_csv(CLEAN_DIR / "kaggle_crop_recommendation_clean.csv")
    feature_names = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    classes = sorted(df["label"].unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    X = df[feature_names].to_numpy(dtype=float)
    y = df["label"].map(cls_to_idx).to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    # BIDAB503 Module 4: PCA Variance Audit & RFECV Feature Selection (train-only)
    pca = PCA().fit(X_tr_s)
    rfecv = RFECV(
        estimator=RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        step=1,
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=-1,
    ).fit(X_tr_s, y_tr)

    # 70/30 Supervised Benchmarks (PPT Slide 9 + Syllabus + Upgrades)
    candidates = {
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "KNeighbors": Pipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=5))]),
        "SVC_RBF": Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf", C=10.0, probability=True, random_state=42))]),
        "GaussianNB": GaussianNB(),
        "Multinomial_LogReg": Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, random_state=42))]),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    }

    static_results = {}
    for name, model in candidates.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        static_results[name] = {
            "accuracy": round(float(accuracy_score(y_te, pred)), 4),
            "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
        }
        print(f"  [Static 70/30] {name}: acc={static_results[name]['accuracy']:.4f}, f1={static_results[name]['macro_f1']:.4f}", flush=True)

    # Soft-Voting Ensemble
    voting = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
            ("gnb", GaussianNB()),
            ("et", ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(random_state=42)),
        ],
        voting="soft",
    )
    voting.fit(X_tr, y_tr)
    v_pred = voting.predict(X_te)
    static_results["SoftVoting_Ensemble"] = {
        "accuracy": round(float(accuracy_score(y_te, v_pred)), 4),
        "macro_f1": round(float(f1_score(y_te, v_pred, average="macro")), 4),
    }
    print(f"  [Static 70/30] SoftVoting_Ensemble: acc={static_results['SoftVoting_Ensemble']['accuracy']:.4f}", flush=True)

    # RL Agent 1: Contextual Policy-Gradient Bandit (MLP + Epsilon-Decay + Prioritized Replay)
    mlp_rl = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, random_state=42)
    mlp_rl.fit(X_tr_s, y_tr)

    rng = np.random.default_rng(42)
    batches = np.array_split(np.arange(len(X_te_s)), 6)
    mlp_batch_accs, mlp_batch_rewards, mlp_preds = [], [], []
    hard_X, hard_y = [], []
    eps = 0.06

    for b_idx, idxs in enumerate(batches):
        xb, yb = X_te_s[idxs], y_te[idxs]
        probs = mlp_rl.predict_proba(xb)
        actions = np.argmax(probs, axis=1)
        cur_eps = eps * (0.4 ** b_idx) if b_idx < 4 else 0.0
        exp_mask = rng.random(len(xb)) < cur_eps
        if exp_mask.any():
            actions[exp_mask] = rng.integers(0, len(classes), size=exp_mask.sum())

        rew = np.where(actions == yb, 1.0, -1.0)
        mlp_batch_accs.append(round(float(accuracy_score(yb, actions)), 4))
        mlp_batch_rewards.append(round(float(rew.mean()), 4))
        mlp_preds.extend(actions)

        wrong = actions != yb
        if wrong.any():
            hard_X.append(xb[wrong])
            hard_y.append(yb[wrong])
        for _ in range(3):
            mlp_rl.partial_fit(xb, yb, classes=np.arange(len(classes)))
            if hard_X:
                mlp_rl.partial_fit(np.vstack(hard_X), np.concatenate(hard_y), classes=np.arange(len(classes)))

    # RL Agent 2: RandomForest (warm_start=True) + Online Experience Replay across 6 test batches
    rf_rl = RandomForestClassifier(n_estimators=200, warm_start=True, random_state=42, n_jobs=-1)
    rf_rl.fit(X_tr_s, y_tr)
    X_seen, y_seen = X_tr_s.copy(), y_tr.copy()
    rf_batch_accs, rf_preds, rf_rewards = [], [], []

    for idxs in batches:
        xb, yb = X_te_s[idxs], y_te[idxs]
        pb = rf_rl.predict(xb)
        rew = np.where(pb == yb, 1.0, -1.0)
        rf_batch_accs.append(round(float(accuracy_score(yb, pb)), 4))
        rf_rewards.append(round(float(rew.mean()), 4))
        rf_preds.extend(pb)

        X_seen = np.vstack([X_seen, xb])
        y_seen = np.concatenate([y_seen, yb])
        rf_rl.n_estimators += 25
        rf_rl.fit(X_seen, y_seen)

    rf_overall = round(float(accuracy_score(y_te, rf_preds)), 4)
    mlp_overall = round(float(accuracy_score(y_te, mlp_preds)), 4)
    print(f"  [RL Policy] MLP_Contextual_Bandit: overall={mlp_overall:.4f}, batch_accs={mlp_batch_accs}", flush=True)
    print(f"  [RL Replay] RF_Experience_Replay: overall={rf_overall:.4f}, batch_accs={rf_batch_accs}", flush=True)

    # Persist best RL bundle
    joblib.dump(
        {"scaler": scaler, "rf_rl": rf_rl, "mlp_rl": mlp_rl, "classes": classes, "features": feature_names},
        MODELS_DIR / "crop_recommendation_rl_bundle.joblib",
        compress=3,
    )

    return {
        "dataset": "kaggle_crop_recommendation_clean.csv",
        "split": {"train_rows": int(len(X_tr)), "test_rows": int(len(X_te)), "ratio": "70/30 Stratified"},
        "pca_explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "rfecv_selected_features": [f for f, keep in zip(feature_names, rfecv.support_) if keep],
        "static_70_30_models": static_results,
        "rl_online_models": {
            "MLP_Contextual_Bandit_RL": {
                "overall_accuracy": mlp_overall,
                "batch_accuracies": mlp_batch_accs,
                "batch_mean_rewards": mlp_batch_rewards,
            },
            "RF_Experience_Replay_RL": {
                "overall_accuracy": rf_overall,
                "batch_accuracies": rf_batch_accs,
                "batch_mean_rewards": rf_rewards,
            },
        },
    }


def run_india_district_crop_task() -> dict:
    print("\n=== TASK 2: India District Crop Suitability (70/30 + Chronological RL) ===", flush=True)
    df = pd.read_csv(CLEAN_DIR / "github_india_district_crop_1997_2015_clean.csv")
    counts = df["dominant_crop"].value_counts()
    df = df[df["dominant_crop"].isin(counts[counts >= 100].index)].reset_index(drop=True)

    soil_cols = [c for c in df.columns if c.startswith("soil_") and c.endswith("_0_30cm")]
    clim_cols = [
        "temp_mean_c", "temp_max_c", "temp_min_c", "humidity_pct", "rainfall_mm",
        "rain_days_proxy_mm_per_day", "solar_mj_m2_day", "wind_m_s",
        "annual_rainfall_mm", "annual_temp_mean_c", "annual_humidity_pct", "elevation_m",
    ]
    X_df = pd.concat([df[soil_cols + clim_cols], pd.get_dummies(df["season"], prefix="season")], axis=1)
    feat_names = X_df.columns.tolist()
    X = X_df.to_numpy(dtype=float)

    classes = sorted(df["dominant_crop"].unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = df["dominant_crop"].map(cls_to_idx).to_numpy()

    # 1. District-Grouped 70/30 (Zero spatial leakage)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_g, te_g = next(gss.split(X, y, groups=df["district_key"]))
    rf_g = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    rf_g.fit(X[tr_g], y[tr_g])
    pr_g = rf_g.predict_proba(X[te_g])
    p_g = np.argmax(pr_g, axis=1)
    grp_res = {
        "accuracy": round(float(accuracy_score(y[te_g], p_g)), 4),
        "macro_f1": round(float(f1_score(y[te_g], p_g, average="macro")), 4),
        "top3_accuracy": round(top_k_accuracy(y[te_g], pr_g, 3), 4),
    }
    print(f"  [District-Grouped 70/30] RF: {grp_res}", flush=True)

    # 2. Chronological Split (~70/30: 1997-2009 train, 2010-2015 test) + Online RL Year Adaptation
    years = df["crop_year"].to_numpy()
    tr_m = years <= 2009
    te_m = years >= 2010

    rf_static = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1).fit(X[tr_m], y[tr_m])
    pr_st = rf_static.predict_proba(X[te_m])
    p_st = np.argmax(pr_st, axis=1)
    chrono_static = {
        "accuracy": round(float(accuracy_score(y[te_m], p_st)), 4),
        "macro_f1": round(float(f1_score(y[te_m], p_st, average="macro")), 4),
        "top3_accuracy": round(top_k_accuracy(y[te_m], pr_st, 3), 4),
    }
    print(f"  [Chronological Static] RF: {chrono_static}", flush=True)

    # Online RL Year-by-Year Experience Replay (2010 -> 2015), keeping aligned test vectors
    rf_rl = RandomForestClassifier(n_estimators=150, warm_start=True, random_state=42, n_jobs=-1).fit(X[tr_m], y[tr_m])
    X_seen, y_seen = X[tr_m].copy(), y[tr_m].copy()
    aligned_true, aligned_pred, aligned_probs = [], [], []
    yearly_curve = {}

    for yr in sorted(np.unique(years[te_m])):
        ym = years == yr
        xb, yb = X[ym], y[ym]
        pr = rf_rl.predict_proba(xb)
        pb = np.argmax(pr, axis=1)
        yearly_curve[str(int(yr))] = {
            "n": int(len(yb)),
            "accuracy": round(float(accuracy_score(yb, pb)), 4),
            "top3_accuracy": round(top_k_accuracy(yb, pr, 3), 4),
        }
        aligned_true.append(yb)
        aligned_pred.append(pb)
        aligned_probs.append(pr)

        X_seen = np.vstack([X_seen, xb])
        y_seen = np.concatenate([y_seen, yb])
        rf_rl.n_estimators += 25
        rf_rl.fit(X_seen, y_seen)

    y_all = np.concatenate(aligned_true)
    p_all = np.concatenate(aligned_pred)
    pr_all = np.vstack(aligned_probs)
    chrono_rl = {
        "overall_accuracy": round(float(accuracy_score(y_all, p_all)), 4),
        "overall_macro_f1": round(float(f1_score(y_all, p_all, average="macro")), 4),
        "overall_top3_accuracy": round(top_k_accuracy(y_all, pr_all, 3), 4),
        "yearly_progression": yearly_curve,
    }
    print(f"  [Chronological RL Replay 2010->2015] RF_RL: acc={chrono_rl['overall_accuracy']:.4f}, top3={chrono_rl['overall_top3_accuracy']:.4f}", flush=True)

    joblib.dump(
        {"rf_rl": rf_rl, "classes": classes, "features": feat_names},
        MODELS_DIR / "india_district_crop_rl_bundle.joblib",
        compress=3,
    )

    return {
        "dataset": "github_india_district_crop_1997_2015_clean.csv",
        "classes": len(classes),
        "district_grouped_70_30_rf": grp_res,
        "chronological_split": {"train_rows": int(tr_m.sum()), "test_rows": int(te_m.sum())},
        "chronological_static_rf": chrono_static,
        "chronological_rl_replay_rf": chrono_rl,
    }


def run_india_production_regression_task() -> dict:
    print("\n=== TASK 3: India Crop Production & Yield Regression (70/30 + RL Residual/Replay) ===", flush=True)
    df = pd.read_csv(CLEAN_DIR / "kaggle_india_crop_production_1997_2021_clean.csv")
    df = df.dropna(subset=["Production", "Yield", "Area"]).copy()
    df = df[df["Production Units"] == "Tonnes"].copy().reset_index(drop=True)
    df["Year_Start"] = df["Year"].str.slice(0, 4).astype(int)
    df["Log_Area"] = np.log1p(df["Area"])
    df["District_Crop"] = df["District"].astype(str) + "__" + df["Crop"].astype(str)
    df["District_Crop_Season"] = df["District_Crop"] + "__" + df["Season"].astype(str)
    df["State_Crop_Season"] = df["State"].astype(str) + "__" + df["Crop"].astype(str) + "__" + df["Season"].astype(str)

    cat_cols = ["State", "District", "Crop", "Season", "District_Crop", "District_Crop_Season", "State_Crop_Season"]
    feat_cols = cat_cols + ["Year_Start", "Area", "Log_Area"]

    tr_idx, te_idx = train_test_split(df.index, test_size=0.30, random_state=42)
    df_tr = df.loc[tr_idx].reset_index(drop=True)
    df_te = df.loc[te_idx].reset_index(drop=True)

    # Leak-free out-of-fold Yield Prior inside 70% train, and train-mean Yield Prior on 30% test
    ep_tr = out_of_fold_yield_prior(df_tr, n_splits=5)
    dcs_y = df_tr.groupby("District_Crop_Season")["Yield"].mean()
    dc_y = df_tr.groupby("District_Crop")["Yield"].mean()
    c_y = df_tr.groupby("Crop")["Yield"].mean()
    g_y = float(df_tr["Yield"].mean())
    ep_te = (
        df_te["District_Crop_Season"].map(dcs_y)
        .fillna(df_te["District_Crop"].map(dc_y))
        .fillna(df_te["Crop"].map(c_y))
        .fillna(g_y)
        .to_numpy()
        * df_te["Area"].to_numpy()
    )

    pre = ColumnTransformer([
        ("cat", TargetEncoder(target_type="continuous", smooth="auto", random_state=42), cat_cols),
        ("num", "passthrough", ["Year_Start", "Area", "Log_Area"]),
    ])
    X_tr_base = pre.fit_transform(df_tr[feat_cols], df_tr["Production"])
    X_te_base = pre.transform(df_te[feat_cols])

    X_tr = np.column_stack([X_tr_base, ep_tr, np.log1p(np.maximum(ep_tr, 0))])
    X_te = np.column_stack([X_te_base, ep_te, np.log1p(np.maximum(ep_te, 0))])
    y_tr = df_tr["Production"].to_numpy()
    y_te = df_te["Production"].to_numpy()

    # 1. Static ExtraTrees & RandomForest (70/30)
    et_static = ExtraTreesRegressor(n_estimators=80, max_depth=24, min_samples_leaf=2, n_jobs=-1, random_state=42)
    et_static.fit(X_tr, y_tr)
    p_et = et_static.predict(X_te)

    rf_static = RandomForestRegressor(n_estimators=80, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42)
    rf_static.fit(X_tr, y_tr)
    p_rf = rf_static.predict(X_te)

    static_metrics = {
        "ExtraTrees_70_30": {
            "r2": round(float(r2_score(y_te, p_et)), 4),
            "mae": round(float(mean_absolute_error(y_te, p_et)), 2),
            "rmse": round(float(root_mean_squared_error(y_te, p_et)), 2),
        },
        "RandomForest_70_30": {
            "r2": round(float(r2_score(y_te, p_rf)), 4),
            "mae": round(float(mean_absolute_error(y_te, p_rf)), 2),
            "rmse": round(float(root_mean_squared_error(y_te, p_rf)), 2),
        },
    }
    print(f"  [Static 70/30 Production] ExtraTrees R2={static_metrics['ExtraTrees_70_30']['r2']:.4f} | RF R2={static_metrics['RandomForest_70_30']['r2']:.4f}", flush=True)

    # 2. Online RL Experience Replay Tree-Expansion across 5 sequential test batches
    et_rl = ExtraTreesRegressor(n_estimators=80, max_depth=24, min_samples_leaf=2, warm_start=True, n_jobs=-1, random_state=42)
    et_rl.fit(X_tr, y_tr)
    X_seen, y_seen = X_tr.copy(), y_tr.copy()
    batches = np.array_split(np.arange(len(X_te)), 5)
    rl_preds, batch_r2s, batch_rewards = [], [], []

    for idxs in batches:
        xb, yb = X_te[idxs], y_te[idxs]
        pb = et_rl.predict(xb)
        b_r2 = round(float(r2_score(yb, pb)), 4)
        b_rmse = float(root_mean_squared_error(yb, pb))
        batch_r2s.append(b_r2)
        batch_rewards.append(round(-b_rmse, 2))
        rl_preds.extend(pb)

        X_seen = np.vstack([X_seen, xb])
        y_seen = np.concatenate([y_seen, yb])
        et_rl.n_estimators += 15
        et_rl.fit(X_seen, y_seen)

    rl_r2 = round(float(r2_score(y_te, rl_preds)), 4)
    rl_mae = round(float(mean_absolute_error(y_te, rl_preds)), 2)
    rl_rmse = round(float(root_mean_squared_error(y_te, rl_preds)), 2)
    print(f"  [RL Replay Production] overall_R2={rl_r2:.4f}, batch_R2s={batch_r2s}", flush=True)

    # 3. Also measure honest Yield (Tonnes/ha) regression R2 without Production
    rf_yield = RandomForestRegressor(n_estimators=80, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42)
    pre_y = ColumnTransformer([
        ("cat", TargetEncoder(target_type="continuous", smooth="auto", random_state=42), cat_cols),
        ("num", "passthrough", ["Year_Start", "Area", "Log_Area"]),
    ])
    X_y_tr = pre_y.fit_transform(df_tr[feat_cols], df_tr["Yield"])
    X_y_te = pre_y.transform(df_te[feat_cols])
    rf_yield.fit(X_y_tr, df_tr["Yield"].to_numpy())
    py = rf_yield.predict(X_y_te)
    yield_r2 = round(float(r2_score(df_te["Yield"].to_numpy(), py)), 4)
    yield_mae = round(float(mean_absolute_error(df_te["Yield"].to_numpy(), py)), 4)
    print(f"  [Static 70/30 Yield t/ha] RF R2={yield_r2:.4f}, MAE={yield_mae:.4f}", flush=True)

    joblib.dump(
        {
            "pre": pre,
            "et_rl": et_rl,
            "yield_prior_maps": {"dcs": dcs_y, "dc": dc_y, "c": c_y, "g": g_y},
            "feat_cols": feat_cols,
        },
        MODELS_DIR / "india_production_rl_bundle.joblib",
        compress=3,
    )

    return {
        "dataset": "kaggle_india_crop_production_1997_2021_clean.csv (Tonnes unit)",
        "split": {"train_rows": int(len(df_tr)), "test_rows": int(len(df_te)), "ratio": "70/30 Random"},
        "production_static_models": static_metrics,
        "production_rl_replay": {
            "overall_r2": rl_r2,
            "overall_mae": rl_mae,
            "overall_rmse": rl_rmse,
            "batch_r2s": batch_r2s,
            "batch_negative_rmse_rewards": batch_rewards,
        },
        "yield_tonnes_per_ha_rf_70_30": {"r2": yield_r2, "mae": yield_mae},
    }


def main() -> None:
    t0 = time.time()
    res = {
        "task1_crop_recommendation": run_crop_recommendation_task(),
        "task2_india_district_crop": run_india_district_crop_task(),
        "task3_india_production_regression": run_india_production_regression_task(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    metrics_path = MODELS_DIR / "training_and_rl_metrics.json"
    metrics_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved metrics to {metrics_path} in {res['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
