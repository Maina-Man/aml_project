#!/usr/bin/env python3
"""
Extract poster-ready dataset metrics + visualizations for the Unified Tabular Learning project.

Usage:
  python extract_tabular_metrics.py --data_dir /path/to/csvs --out_dir ./tabular_metrics_output

Expected files in data_dir:
  covtype_train.csv, covtype_test.csv
  heloc_train.csv, heloc_test.csv
  higgs_train.csv, higgs_test.csv
"""
import os
import argparse
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def shannon_entropy(proportions: np.ndarray) -> float:
    p = proportions[proportions > 0]
    return float(-(p * np.log2(p)).sum())

def infer_feature_types(df: pd.DataFrame, exclude_cols=set()):
    types = {"binary": [], "integer": [], "continuous": [], "other": []}
    for c in df.columns:
        if c in exclude_cols:
            continue
        s = df[c]
        if not pd.api.types.is_numeric_dtype(s):
            types["other"].append(c)
            continue
        vals = pd.unique(s.dropna())
        if len(vals) > 0 and set(np.unique(vals)).issubset({0, 1}):
            types["binary"].append(c)
        elif pd.api.types.is_integer_dtype(s):
            types["integer"].append(c)
        else:
            types["continuous"].append(c)
    return types

def detect_and_mark_missing(df: pd.DataFrame, dataset: str, feature_cols):
    out = df.copy()
    sentinel_info = {}
    if dataset == "heloc":
        sentinel_mask = out[feature_cols] < 0
        sentinel_info["rule"] = "value < 0 treated as missing"
        sentinel_info["sentinel_count"] = int(sentinel_mask.sum().sum())
        out.loc[:, feature_cols] = out[feature_cols].astype("float64").mask(sentinel_mask, np.nan)
    elif dataset == "higgs":
        sentinel_mask = out[feature_cols] == -999.0
        sentinel_info["rule"] = "value == -999.0 treated as missing"
        sentinel_info["sentinel_count"] = int(sentinel_mask.sum().sum())
        out.loc[:, feature_cols] = out[feature_cols].mask(sentinel_mask, np.nan)
    else:
        sentinel_info["rule"] = "none"
        sentinel_info["sentinel_count"] = 0

    miss_per_feat = out[feature_cols].isna().mean().sort_values(ascending=False)
    rows_with_any_missing = float(out[feature_cols].isna().any(axis=1).mean())
    max_missing_in_row = int(out[feature_cols].isna().sum(axis=1).max())
    return out, sentinel_info, miss_per_feat, rows_with_any_missing, max_missing_in_row

def median_impute(df: pd.DataFrame, cols):
    out = df.copy()
    med = out[cols].median(numeric_only=True)
    out.loc[:, cols] = out[cols].fillna(med)
    return out

def standardize(df: pd.DataFrame, cols):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[cols].to_numpy())
    return X

def pca_cumulative_variance(X, max_components=20):
    k = min(max_components, X.shape[1])
    pca = PCA(n_components=k, random_state=0)
    pca.fit(X)
    return np.cumsum(pca.explained_variance_ratio_)

def corr_summary(df: pd.DataFrame, cols, sample_rows=None, seed=0):
    sub = df[cols]
    if sample_rows is not None and len(sub) > sample_rows:
        sub = sub.sample(sample_rows, random_state=seed)
    corr = sub.corr(numeric_only=True)
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    abs_upper = upper.abs().stack().values
    if abs_upper.size == 0:
        return {"avg_abs_corr": np.nan, "max_abs_corr": np.nan, "num_pairs_gt_0_9": 0}, corr
    return {
        "avg_abs_corr": float(np.nanmean(abs_upper)),
        "max_abs_corr": float(np.nanmax(abs_upper)),
        "num_pairs_gt_0_9": int(np.sum(abs_upper > 0.9))
    }, corr

def save_plot(fig, out_dir, filename):
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path

def analyze_dataset(name, train_path, test_path, dataset_kind, out_dir, corr_sample=50000):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    if dataset_kind == "covtype":
        target_col = "Cover_Type"
        id_cols = []
        feature_cols = [c for c in train.columns if c != target_col]
    elif dataset_kind == "heloc":
        possible = [c for c in train.columns if c.lower() in ["riskperformance", "risk_performance", "risk performance"]]
        target_col = possible[0] if possible else train.columns[-1]
        id_cols = []
        feature_cols = [c for c in train.columns if c != target_col]
    elif dataset_kind == "higgs":
        candidates = [c for c in train.columns if c.lower() in ["label", "class", "target"]]
        target_col = candidates[0] if candidates else train.columns[-1]
        id_cols = [c for c in train.columns if c.lower() in ["eventid", "id"]]
        weight_cols = [c for c in train.columns if c.lower() == "weight"]
        exclude = set([target_col]) | set(id_cols) | set(weight_cols)
        feature_cols = [c for c in train.columns if c not in exclude]
    else:
        raise ValueError("Unknown dataset_kind")

    ftypes = infer_feature_types(train, exclude_cols=set([target_col]) | set(id_cols))
    train_marked, sentinel_info, miss_per_feat, rows_with_any_missing, max_missing_in_row = detect_and_mark_missing(
        train, dataset_kind, feature_cols
    )

    y = train[target_col]
    counts = y.value_counts(dropna=False).sort_index() if dataset_kind == "covtype" else y.value_counts(dropna=False)
    proportions = (counts / counts.sum()).to_numpy()
    label_entropy = shannon_entropy(proportions)
    imbalance_ratio = float(counts.max() / counts.min()) if len(counts) > 1 else np.nan

    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(train_marked[c])]
    means = train_marked[numeric_cols].mean(numeric_only=True)
    stds = train_marked[numeric_cols].std(numeric_only=True)

    imputed = median_impute(train_marked, numeric_cols)
    corr_stats, corr_mat = corr_summary(imputed, numeric_cols, sample_rows=(corr_sample if dataset_kind=="higgs" else None))

    X_std = standardize(imputed, numeric_cols)
    cumvar = pca_cumulative_variance(X_std, max_components=20)

    # Plots
    fig = plt.figure()
    ax = plt.gca()
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_title(f"{name}: label distribution")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    save_plot(fig, out_dir, f"{dataset_kind}_label_distribution.png")

    topk = miss_per_feat.head(20)
    fig = plt.figure(figsize=(8,4))
    ax = plt.gca()
    ax.bar(range(len(topk)), topk.values)
    ax.set_title(f"{name}: top missingness (fraction)")
    ax.set_xlabel("Feature (top 20)")
    ax.set_ylabel("Missing fraction")
    ax.set_xticks(range(len(topk)))
    ax.set_xticklabels(topk.index, rotation=80, ha="right", fontsize=7)
    save_plot(fig, out_dir, f"{dataset_kind}_missingness_top20.png")

    fig = plt.figure()
    ax = plt.gca()
    ax.hist(stds.dropna().values, bins=40)
    ax.set_title(f"{name}: feature std (numeric)")
    ax.set_xlabel("Std")
    ax.set_ylabel("Frequency")
    save_plot(fig, out_dir, f"{dataset_kind}_feature_std_hist.png")

    corr_to_plot = corr_mat
    if corr_to_plot.shape[0] > 60:
        corr_to_plot = corr_to_plot.iloc[:60, :60]
    fig = plt.figure(figsize=(6,5))
    ax = plt.gca()
    im = ax.imshow(corr_to_plot.to_numpy(), aspect="auto", vmin=-1, vmax=1)
    ax.set_title(f"{name}: correlation heatmap (subset)" if corr_mat.shape[0] > 60 else f"{name}: correlation heatmap")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_plot(fig, out_dir, f"{dataset_kind}_corr_heatmap.png")

    fig = plt.figure()
    ax = plt.gca()
    ax.plot(np.arange(1, len(cumvar)+1), cumvar)
    ax.set_title(f"{name}: PCA cumulative explained variance")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_ylim(0, 1.02)
    save_plot(fig, out_dir, f"{dataset_kind}_pca_cumvar.png")

    overview = {
        "dataset": name,
        "train_rows": int(train.shape[0]),
        "test_rows": int(test.shape[0]),
        "n_features": int(len(feature_cols)),
        "n_binary_features": int(len(ftypes["binary"])),
        "n_integer_features": int(len(ftypes["integer"])),
        "n_continuous_features": int(len(ftypes["continuous"])),
        "n_other_features": int(len(ftypes["other"])),
        "target_col": target_col,
        "task_type": "multiclass" if dataset_kind=="covtype" else "binary",
        "n_classes": int(len(counts)),
        "label_entropy_bits": label_entropy,
        "imbalance_ratio": imbalance_ratio,
        "rows_with_any_missing_frac": rows_with_any_missing,
        "max_missing_features_in_row": max_missing_in_row,
        "sentinel_rule": sentinel_info["rule"],
        "sentinel_count": sentinel_info["sentinel_count"],
        "avg_abs_corr": corr_stats["avg_abs_corr"],
        "max_abs_corr": corr_stats["max_abs_corr"],
        "num_pairs_abs_corr_gt_0_9": corr_stats["num_pairs_gt_0_9"],
        "avg_feature_std": float(stds.mean()),
        "median_feature_std": float(stds.median()),
    }

    label_table = counts.rename_axis("label").reset_index(name="count")
    label_table["proportion"] = label_table["count"] / label_table["count"].sum()
    missing_table = miss_per_feat.rename("missing_fraction").reset_index().rename(columns={"index": "feature"})
    return overview, label_table, missing_table

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--corr_sample", type=int, default=50000, help="Rows to sample for correlation on HIGGS.")
    ap.add_argument("--zip", action="store_true", help="Also create a zip of out_dir.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    files = {
        "covtype_train": os.path.join(args.data_dir, "covtype_train.csv"),
        "covtype_test":  os.path.join(args.data_dir, "covtype_test.csv"),
        "heloc_train":   os.path.join(args.data_dir, "heloc_train.csv"),
        "heloc_test":    os.path.join(args.data_dir, "heloc_test.csv"),
        "higgs_train":   os.path.join(args.data_dir, "higgs_train.csv"),
        "higgs_test":    os.path.join(args.data_dir, "higgs_test.csv"),
    }
    for k,p in files.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required file: {p}")

    datasets = [
        ("CoverType", files["covtype_train"], files["covtype_test"], "covtype"),
        ("HELOC",     files["heloc_train"],   files["heloc_test"],   "heloc"),
        ("HIGGS",     files["higgs_train"],   files["higgs_test"],   "higgs"),
    ]

    overviews = []
    label_tables = {}
    missing_tables = {}

    for name, tr, te, kind in datasets:
        ov, lt, mt = analyze_dataset(name, tr, te, kind, args.out_dir, corr_sample=args.corr_sample)
        overviews.append(ov)
        label_tables[kind] = lt
        missing_tables[kind] = mt

    overview_df = pd.DataFrame(overviews)
    overview_df.to_csv(os.path.join(args.out_dir, "dataset_overview_metrics.csv"), index=False)
    for kind, lt in label_tables.items():
        lt.to_csv(os.path.join(args.out_dir, f"{kind}_label_distribution.csv"), index=False)
    for kind, mt in missing_tables.items():
        mt.head(200).to_csv(os.path.join(args.out_dir, f"{kind}_missingness_top200.csv"), index=False)

    # Dataset contribution plot
    fig = plt.figure()
    ax = plt.gca()
    ax.bar(overview_df["dataset"], overview_df["train_rows"])
    ax.set_title("Train-set size per dataset")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Train rows")
    save_plot(fig, args.out_dir, "train_size_per_dataset.png")

    if args.zip:
        zip_path = os.path.join(os.path.dirname(args.out_dir.rstrip("/")), "tabular_metrics_output.zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for root, _, files in os.walk(args.out_dir):
                for f in files:
                    z.write(os.path.join(root, f), arcname=f)
        print(f"Zipped outputs to: {zip_path}")

    print("Wrote metrics + plots to:", args.out_dir)
    print(overview_df)

if __name__ == "__main__":
    main()
