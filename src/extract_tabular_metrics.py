import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ADD_MISSING_INDICATORS = True   
STANDARDIZE = True             
RANDOM_SEED = 10               # for reproducibility

# Paths (no CLI args)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed_unified")
os.makedirs(OUT_DIR, exist_ok=True)

# Helpers
def _find_col(df: pd.DataFrame, candidates):
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None

def _infer_id_col(df: pd.DataFrame):
    for c in df.columns:
        if "id" in c.lower():
            return c
    return None

def _infer_weight_col(df: pd.DataFrame):
    for c in df.columns:
        if "weight" in c.lower():
            return c
    return None

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _safe_np(x):
    return np.asarray(x)

# CoverType
def preprocess_covtype(train_df: pd.DataFrame, test_df: pd.DataFrame):
    # Target column name in description is Cover_Type
    target_col = _find_col(train_df, ["Cover_Type"]) or train_df.columns[-1]

    feat_cols = [c for c in train_df.columns if c != target_col]

    binary_cols = [c for c in feat_cols if c.startswith("Wilderness_Area") or c.startswith("Soil_Type")]
    cont_cols = [c for c in feat_cols if c not in binary_cols]

    # Basic sanity
    if len(binary_cols) == 0:
        # fallback
        binary_cols = [c for c in feat_cols if set(pd.unique(train_df[c].dropna())).issubset({0, 1})]
        cont_cols = [c for c in feat_cols if c not in binary_cols]
        print("⚠️ CoverType: could not find Wilderness_Area*/Soil_Type* by name. Fell back to value-based binary detection.")

    # Impute continuous
    cont_imputer = SimpleImputer(strategy="median")
    Xtr_cont = cont_imputer.fit_transform(train_df[cont_cols]) if cont_cols else np.zeros((len(train_df), 0))
    Xte_cont = cont_imputer.transform(test_df[cont_cols]) if cont_cols else np.zeros((len(test_df), 0))

    if STANDARDIZE and cont_cols:
        cont_scaler = StandardScaler()
        Xtr_cont = cont_scaler.fit_transform(Xtr_cont)
        Xte_cont = cont_scaler.transform(Xte_cont)
    else:
        cont_scaler = None

    Xtr_bin = train_df[binary_cols].to_numpy(dtype=np.float32) if binary_cols else np.zeros((len(train_df), 0), dtype=np.float32)
    Xte_bin = test_df[binary_cols].to_numpy(dtype=np.float32) if binary_cols else np.zeros((len(test_df), 0), dtype=np.float32)

    X_train = np.concatenate([Xtr_cont, Xtr_bin], axis=1).astype(np.float32)
    X_test  = np.concatenate([Xte_cont, Xte_bin], axis=1).astype(np.float32)

    # Labels
    y_raw = train_df[target_col].to_numpy()
    y_train = (y_raw.astype(np.int64) - 1).astype(np.int64)

    meta = {
        "dataset": "covtype",
        "target_col": target_col,
        "cont_cols": cont_cols,
        "binary_cols": binary_cols,
        "X_order": cont_cols + binary_cols,
        "label_encoding": {"raw": "1..7", "used_for_models": "0..6 (raw-1)"},
        "cont_imputer": cont_imputer,
        "cont_scaler": cont_scaler,
    }
    return X_train, y_train, X_test, y_raw.astype(np.int64), meta

# HELOC
def preprocess_heloc(train_df: pd.DataFrame, test_df: pd.DataFrame):
    # Typical target
    target_col = _find_col(train_df, ["RiskPerformance", "Risk_Performance"]) or train_df.columns[-1]
    feat_cols = [c for c in train_df.columns if c != target_col]

    Xtr = train_df[feat_cols].copy()
    Xte = test_df[feat_cols].copy()

    # Missing
    tr_missing = (Xtr < 0)
    te_missing = (Xte < 0)

    Xtr = Xtr.mask(tr_missing, np.nan).astype(np.float32)
    Xte = Xte.mask(te_missing, np.nan).astype(np.float32)

    imputer = SimpleImputer(strategy="median")
    Xtr_imp = imputer.fit_transform(Xtr)
    Xte_imp = imputer.transform(Xte)

    ind_cols = []
    if ADD_MISSING_INDICATORS:
        Xtr_ind = tr_missing.to_numpy(dtype=np.float32)
        Xte_ind = te_missing.to_numpy(dtype=np.float32)
        Xtr_imp = np.concatenate([Xtr_imp, Xtr_ind], axis=1)
        Xte_imp = np.concatenate([Xte_imp, Xte_ind], axis=1)
        ind_cols = [f"{c}__missing" for c in feat_cols]

    if STANDARDIZE:
        scaler = StandardScaler()
        Xtr_out = scaler.fit_transform(Xtr_imp).astype(np.float32)
        Xte_out = scaler.transform(Xte_imp).astype(np.float32)
    else:
        scaler = None
        Xtr_out = Xtr_imp.astype(np.float32)
        Xte_out = Xte_imp.astype(np.float32)

    # Labels
    y_raw = train_df[target_col].astype(str).str.strip().str.lower()
    y = y_raw.map({"good": 1, "bad": 0}).to_numpy(dtype=np.int64)

    if np.any(pd.isna(y)):
        bad_vals = train_df.loc[pd.isna(y), target_col].unique()
        raise ValueError(f"Unrecognized HELOC labels in {target_col}: {bad_vals}")

    meta = {
        "dataset": "heloc",
        "target_col": target_col,
        "feat_cols": feat_cols,
        "missing_rule": "values < 0 treated as missing",
        "add_missing_indicators": ADD_MISSING_INDICATORS,
        "ind_cols": ind_cols,
        "X_order": feat_cols + ind_cols,
        "label_encoding": {"good": 1, "bad": 0},
        "imputer": imputer,
        "scaler": scaler,
    }
    return Xtr_out, y, Xte_out, meta

# HIGGS
def preprocess_higgs(train_df: pd.DataFrame, test_df: pd.DataFrame):
    # Identify label/target, id, weight
    target_col = _find_col(train_df, ["Label", "label", "Class", "class", "Target", "target"]) or train_df.columns[-1]
    id_col = _infer_id_col(train_df)
    weight_col = _infer_weight_col(train_df)

    exclude = {target_col}
    if id_col is not None:
        exclude.add(id_col)
    if weight_col is not None:
        exclude.add(weight_col)

    feat_cols = [c for c in train_df.columns if c not in exclude]

    Xtr = train_df[feat_cols].copy()
    Xte = test_df[feat_cols].copy()

    # Missing
    tr_missing = (Xtr == -999.0)
    te_missing = (Xte == -999.0)

    Xtr = Xtr.mask(tr_missing, np.nan).astype(np.float32)
    Xte = Xte.mask(te_missing, np.nan).astype(np.float32)

    imputer = SimpleImputer(strategy="median")
    Xtr_imp = imputer.fit_transform(Xtr)
    Xte_imp = imputer.transform(Xte)

    ind_cols = []
    if ADD_MISSING_INDICATORS:
        Xtr_ind = tr_missing.to_numpy(dtype=np.float32)
        Xte_ind = te_missing.to_numpy(dtype=np.float32)
        Xtr_imp = np.concatenate([Xtr_imp, Xtr_ind], axis=1)
        Xte_imp = np.concatenate([Xte_imp, Xte_ind], axis=1)
        ind_cols = [f"{c}__missing" for c in feat_cols]

    if STANDARDIZE:
        scaler = StandardScaler()
        Xtr_out = scaler.fit_transform(Xtr_imp).astype(np.float32)
        Xte_out = scaler.transform(Xte_imp).astype(np.float32)
    else:
        scaler = None
        Xtr_out = Xtr_imp.astype(np.float32)
        Xte_out = Xte_imp.astype(np.float32)

    # Labels
    y_raw = train_df[target_col]
    if pd.api.types.is_numeric_dtype(y_raw):
        y = y_raw.to_numpy(dtype=np.int64)
    else:
        y = (
            y_raw.astype(str).str.strip().str.lower()
            .map({"s": 1, "b": 0, "signal": 1, "background": 0})
            .to_numpy(dtype=np.int64)
        )
        if np.any(pd.isna(y)):
            bad_vals = y_raw[pd.isna(y)].unique()
            raise ValueError(f"Unrecognized HIGGS labels in {target_col}: {bad_vals}")

    ids_train = train_df[id_col].to_numpy() if id_col is not None else np.array([])
    ids_test  = test_df[id_col].to_numpy() if id_col is not None else np.array([])
    w_train   = train_df[weight_col].to_numpy(dtype=np.float32) if weight_col is not None else np.array([])

    meta = {
        "dataset": "higgs",
        "target_col": target_col,
        "id_col": id_col,
        "weight_col": weight_col,
        "feat_cols": feat_cols,
        "missing_rule": "-999.0 treated as missing",
        "add_missing_indicators": ADD_MISSING_INDICATORS,
        "ind_cols": ind_cols,
        "X_order": feat_cols + ind_cols,
        "label_encoding": "0/1 or b/s mapped to 0/1",
        "imputer": imputer,
        "scaler": scaler,
    }
    return Xtr_out, y, Xte_out, ids_train, ids_test, w_train, meta

# Main
def main():
    print("▶ Loading data from:", DATA_DIR)

    required = [
        "covtype_train.csv", "covtype_test.csv",
        "heloc_train.csv", "heloc_test.csv",
        "higgs_train.csv", "higgs_test.csv",
    ]
    missing = [f for f in required if not os.path.exists(os.path.join(DATA_DIR, f))]
    if missing:
        raise FileNotFoundError(f"Missing files in {DATA_DIR}: {missing}")

    cov_tr = pd.read_csv(os.path.join(DATA_DIR, "covtype_train.csv"))
    cov_te = pd.read_csv(os.path.join(DATA_DIR, "covtype_test.csv"))
    hel_tr = pd.read_csv(os.path.join(DATA_DIR, "heloc_train.csv"))
    hel_te = pd.read_csv(os.path.join(DATA_DIR, "heloc_test.csv"))
    hig_tr = pd.read_csv(os.path.join(DATA_DIR, "higgs_train.csv"))
    hig_te = pd.read_csv(os.path.join(DATA_DIR, "higgs_test.csv"))

    # Preprocess
    Xc_tr, yc_tr, Xc_te, yc_raw, cov_meta = preprocess_covtype(cov_tr, cov_te)
    Xh_tr, yh_tr, Xh_te, hel_meta = preprocess_heloc(hel_tr, hel_te)
    Xg_tr, yg_tr, Xg_te, ids_tr, ids_te, w_tr, hig_meta = preprocess_higgs(hig_tr, hig_te)

    # Sanity
    for name, X in [("covtype", Xc_tr), ("heloc", Xh_tr), ("higgs", Xg_tr)]:
        if np.isnan(X).any():
            raise ValueError(f"NaNs remain after preprocessing in {name}!")

    # Save NPZs
    np.savez_compressed(
        os.path.join(OUT_DIR, "covtype_preprocessed.npz"),
        X_train=Xc_tr, y_train=yc_tr, y_train_raw=yc_raw, X_test=Xc_te,
        feature_order=_safe_np(cov_meta["X_order"]),
    )
    np.savez_compressed(
        os.path.join(OUT_DIR, "heloc_preprocessed.npz"),
        X_train=Xh_tr, y_train=yh_tr, X_test=Xh_te,
        feature_order=_safe_np(hel_meta["X_order"]),
    )
    np.savez_compressed(
        os.path.join(OUT_DIR, "higgs_preprocessed.npz"),
        X_train=Xg_tr, y_train=yg_tr, X_test=Xg_te,
        ids_train=ids_tr, ids_test=ids_te, weight_train=w_tr,
        feature_order=_safe_np(hig_meta["X_order"]),
    )

    # Save fitted preprocessing objects and metadata for reproducibility
    meta_bundle = {
        "random_seed": RANDOM_SEED,
        "ADD_MISSING_INDICATORS": ADD_MISSING_INDICATORS,
        "STANDARDIZE": STANDARDIZE,
        "covtype": cov_meta,
        "heloc": hel_meta,
        "higgs": hig_meta,
    }
    with open(os.path.join(OUT_DIR, "preprocess_meta.pkl"), "wb") as f:
        pickle.dump(meta_bundle, f)

    summary = {
        "covtype": {
            "X_train_shape": list(Xc_tr.shape),
            "X_test_shape": list(Xc_te.shape),
            "n_cont": len(cov_meta["cont_cols"]),
            "n_binary": len(cov_meta["binary_cols"]),
            "label_space": "7-class (stored as 0..6 for models; raw saved too)",
        },
        "heloc": {
            "X_train_shape": list(Xh_tr.shape),
            "X_test_shape": list(Xh_te.shape),
            "n_features_before_indicators": len(hel_meta["feat_cols"]),
            "missing_indicators": ADD_MISSING_INDICATORS,
            "label_space": "binary (Good=1, Bad=0)",
        },
        "higgs": {
            "X_train_shape": list(Xg_tr.shape),
            "X_test_shape": list(Xg_te.shape),
            "n_features_before_indicators": len(hig_meta["feat_cols"]),
            "missing_indicators": ADD_MISSING_INDICATORS,
            "id_col": hig_meta["id_col"],
            "weight_col": hig_meta["weight_col"],
            "label_space": "binary (signal=1, background=0)",
        },
    }
    with open(os.path.join(OUT_DIR, "preprocess_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("✅ Preprocessing complete")
    print("📁 Outputs written to:", OUT_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
