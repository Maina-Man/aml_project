import os, json, pickle, argparse
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def is_binary_series(s: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(s):
        return False
    vals = pd.unique(s.dropna())
    return len(vals) > 0 and set(np.unique(vals)).issubset({0, 1})

def preprocess_covtype(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col="Cover_Type"):
    feat_cols = [c for c in train_df.columns if c != target_col]
    binary_cols = [c for c in feat_cols if is_binary_series(train_df[c])]
    cont_cols = [c for c in feat_cols if c not in binary_cols]

    imp = SimpleImputer(strategy="median")
    tr_cont = imp.fit_transform(train_df[cont_cols])
    te_cont = imp.transform(test_df[cont_cols])

    scaler = StandardScaler()
    tr_cont = scaler.fit_transform(tr_cont)
    te_cont = scaler.transform(te_cont)

    tr_bin = train_df[binary_cols].to_numpy(dtype=np.float32)
    te_bin = test_df[binary_cols].to_numpy(dtype=np.float32)

    X_train = np.concatenate([tr_cont, tr_bin], axis=1).astype(np.float32)
    X_test  = np.concatenate([te_cont, te_bin], axis=1).astype(np.float32)

    y_raw = train_df[target_col].to_numpy()
    y_train = (y_raw - 1).astype(np.int64)

    meta = {
        "target_col": target_col,
        "cont_cols": cont_cols,
        "binary_cols": binary_cols,
        "imputer": imp,
        "scaler": scaler,
        "y_offset": 1,
        "X_order": cont_cols + binary_cols,
    }
    return X_train, y_train, X_test, y_raw.astype(np.int64), meta

def preprocess_heloc(train_df: pd.DataFrame, test_df: pd.DataFrame, add_missing_indicators=True, target_col=None):
    if target_col is None:
        candidates = [c for c in train_df.columns if c.lower() in ["riskperformance", "risk_performance", "risk performance"]]
        target_col = candidates[0] if candidates else train_df.columns[-1]
    feat_cols = [c for c in train_df.columns if c != target_col]

    trX = train_df[feat_cols].copy()
    teX = test_df[feat_cols].copy()

    tr_missing_mask = trX < 0
    te_missing_mask = teX < 0
    trX = trX.mask(tr_missing_mask, np.nan).astype(np.float32)
    teX = teX.mask(te_missing_mask, np.nan).astype(np.float32)

    imp = SimpleImputer(strategy="median")
    Xtr = imp.fit_transform(trX)
    Xte = imp.transform(teX)

    ind_cols = []
    if add_missing_indicators:
        tr_ind = tr_missing_mask.to_numpy(dtype=np.float32)
        te_ind = te_missing_mask.to_numpy(dtype=np.float32)
        Xtr = np.concatenate([Xtr, tr_ind], axis=1)
        Xte = np.concatenate([Xte, te_ind], axis=1)
        ind_cols = [f"{c}__missing" for c in feat_cols]

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr).astype(np.float32)
    Xte = scaler.transform(Xte).astype(np.float32)

    y = train_df[target_col].astype(str).str.lower().map({"good": 1, "bad": 0}).to_numpy(dtype=np.int64)

    meta = {
        "target_col": target_col,
        "feat_cols": feat_cols,
        "add_missing_indicators": add_missing_indicators,
        "ind_cols": ind_cols,
        "imputer": imp,
        "scaler": scaler,
        "label_map": {"good": 1, "bad": 0},
        "X_order": feat_cols + ind_cols,
    }
    return Xtr, y, Xte, meta

def preprocess_higgs(train_df: pd.DataFrame, test_df: pd.DataFrame, add_missing_indicators=True, target_col=None):
    if target_col is None:
        candidates = [c for c in train_df.columns if c.lower() in ["label", "class", "target"]]
        target_col = candidates[0] if candidates else train_df.columns[-1]
    id_col = next((c for c in train_df.columns if c.lower() in ["eventid", "id"]), None)
    weight_col = next((c for c in train_df.columns if c.lower() == "weight"), None)

    exclude = set([target_col])
    if id_col: exclude.add(id_col)
    if weight_col: exclude.add(weight_col)
    feat_cols = [c for c in train_df.columns if c not in exclude]

    trX = train_df[feat_cols].copy()
    teX = test_df[feat_cols].copy()

    tr_missing_mask = trX == -999.0
    te_missing_mask = teX == -999.0
    trX = trX.mask(tr_missing_mask, np.nan).astype(np.float32)
    teX = teX.mask(te_missing_mask, np.nan).astype(np.float32)

    imp = SimpleImputer(strategy="median")
    Xtr = imp.fit_transform(trX)
    Xte = imp.transform(teX)

    ind_cols = []
    if add_missing_indicators:
        tr_ind = tr_missing_mask.to_numpy(dtype=np.float32)
        te_ind = te_missing_mask.to_numpy(dtype=np.float32)
        Xtr = np.concatenate([Xtr, tr_ind], axis=1)
        Xte = np.concatenate([Xte, te_ind], axis=1)
        ind_cols = [f"{c}__missing" for c in feat_cols]

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr).astype(np.float32)
    Xte = scaler.transform(Xte).astype(np.float32)

    y_raw = train_df[target_col]
    if pd.api.types.is_numeric_dtype(y_raw):
        y = y_raw.to_numpy(dtype=np.int64)
    else:
        y = y_raw.astype(str).str.lower().map({"s": 1, "b": 0, "signal": 1, "background": 0}).to_numpy(dtype=np.int64)

    meta = {
        "target_col": target_col,
        "id_col": id_col,
        "weight_col": weight_col,
        "feat_cols": feat_cols,
        "add_missing_indicators": add_missing_indicators,
        "ind_cols": ind_cols,
        "imputer": imp,
        "scaler": scaler,
        "label_map": {"s": 1, "b": 0},
        "X_order": feat_cols + ind_cols,
    }
    return Xtr, y, Xte, meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--missing_indicators", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cov_tr = pd.read_csv(os.path.join(args.data_dir, "covtype_train.csv"))
    cov_te = pd.read_csv(os.path.join(args.data_dir, "covtype_test.csv"))
    hel_tr = pd.read_csv(os.path.join(args.data_dir, "heloc_train.csv"))
    hel_te = pd.read_csv(os.path.join(args.data_dir, "heloc_test.csv"))
    hig_tr = pd.read_csv(os.path.join(args.data_dir, "higgs_train.csv"))
    hig_te = pd.read_csv(os.path.join(args.data_dir, "higgs_test.csv"))

    X_cov_tr, y_cov_tr, X_cov_te, y_cov_raw, cov_meta = preprocess_covtype(cov_tr, cov_te)
    X_hel_tr, y_hel_tr, X_hel_te, hel_meta = preprocess_heloc(hel_tr, hel_te, add_missing_indicators=args.missing_indicators)
    X_hig_tr, y_hig_tr, X_hig_te, hig_meta = preprocess_higgs(hig_tr, hig_te, add_missing_indicators=args.missing_indicators)

    np.savez_compressed(os.path.join(args.out_dir, "covtype_preprocessed.npz"),
                        X_train=X_cov_tr, y_train=y_cov_tr, X_test=X_cov_te, y_train_raw=y_cov_raw)
    np.savez_compressed(os.path.join(args.out_dir, "heloc_preprocessed.npz"),
                        X_train=X_hel_tr, y_train=y_hel_tr, X_test=X_hel_te)
    np.savez_compressed(os.path.join(args.out_dir, "higgs_preprocessed.npz"),
                        X_train=X_hig_tr, y_train=y_hig_tr, X_test=X_hig_te)

    with open(os.path.join(args.out_dir, "preprocess_meta.pkl"), "wb") as f:
        pickle.dump({"covtype": cov_meta, "heloc": hel_meta, "higgs": hig_meta}, f)

    summary = {
        "covtype": {"X_train_shape": list(X_cov_tr.shape), "X_test_shape": list(X_cov_te.shape),
                    "binary_cols": len(cov_meta["binary_cols"]), "cont_cols": len(cov_meta["cont_cols"])},
        "heloc": {"X_train_shape": list(X_hel_tr.shape), "X_test_shape": list(X_hel_te.shape),
                  "feat_cols": len(hel_meta["feat_cols"]), "missing_indicators": hel_meta["add_missing_indicators"]},
        "higgs": {"X_train_shape": list(X_hig_tr.shape), "X_test_shape": list(X_hig_te.shape),
                  "feat_cols": len(hig_meta["feat_cols"]), "missing_indicators": hig_meta["add_missing_indicators"]},
    }
    with open(os.path.join(args.out_dir, "preprocess_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved preprocessed arrays to:", args.out_dir)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
