"""
Frozen data pipeline for Q//Horizon 2026 (UCI Electrical Grid Stability).
Produces: data/processed/data_splits.npz, data/processed/scalers.pkl, data/processed/top8_features.json

Contract (see docs/contract.md):
- Drop 'stab' (target leakage: stabf = sign(stab)) and 'p1' (p1 = -(p2+p3+p4) to ~6e-15).
- Encode stabf: stable=1, unstable=0.
- Remaining 11 features in fixed order: tau1, tau2, tau3, tau4, p2, p3, p4, g1, g2, g3, g4.
- Stratified split: 1200 train / 300 val / 500 test, split seed 42.
- Scalers fit on TRAIN only:
  - StandardScaler: z-score (no clipping). For OOR values, sklearn transforms using train mean/std.
  - MinMaxScaler(feature_range=(0, pi)): linearly maps train min/max to [0, pi]. OOR values extrapolate beyond bounds.
- Mutual Information on TRAIN only, random_state=42. Top-8 indices saved.
- All outputs are deterministic given the raw CSV.
"""
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Fixed constants per contract
SPLIT_SEED = 42
MI_SEED = 42
N_TRAIN = 1200
N_VAL = 300
N_TEST = 500
FEATURE_NAMES = ["tau1", "tau2", "tau3", "tau4", "p2", "p3", "p4", "g1", "g2", "g3", "g4"]
RAW_CSV = Path("data/raw/Data_for_UCI_named.csv")
PROCESSED_DIR = Path("data/processed")
NPZ_PATH = PROCESSED_DIR / "data_splits.npz"
SCALERS_PATH = PROCESSED_DIR / "scalers.pkl"
TOP8_PATH = PROCESSED_DIR / "top8_features.json"

EXPECTED_SHA256 = "7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83"


def _verify_csv_integrity() -> None:
    import hashlib
    h = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    if h != EXPECTED_SHA256:
        raise RuntimeError(f"CSV sha256 mismatch: got {h}, expected {EXPECTED_SHA256}")


def _verify_p1_identity(df: pd.DataFrame) -> None:
    """Verify p1 == -(p2+p3+p4) to machine precision."""
    diff = df["p1"] + (df["p2"] + df["p3"] + df["p4"])
    max_abs = diff.abs().max()
    if max_abs > 1e-12:
        raise RuntimeError(f"p1 identity violated: max|p1 + (p2+p3+p4)| = {max_abs:.2e}")


def _load_and_clean() -> tuple[np.ndarray, np.ndarray]:
    """Load raw CSV, drop leakage/redundant cols, encode target. Returns (X_11feat, y_binary)."""
    _verify_csv_integrity()
    df = pd.read_csv(RAW_CSV)
    if len(df) != 10000:
        raise RuntimeError(f"Expected 10000 rows, got {len(df)}")

    _verify_p1_identity(df)

    # Target encoding: stable=1, unstable=0
    y = (df["stabf"] == "stable").astype(np.int64).values

    # Drop stab (leakage) and p1 (redundant)
    X = df[FEATURE_NAMES].values.astype(np.float64)

    if X.shape != (10000, 11):
        raise RuntimeError(f"Expected (10000, 11) feature matrix, got {X.shape}")
    return X, y


def _stratified_split(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx, test_idx) into original 10000-row order."""
    # Per contract: use a stratified 2000-row subset (1200/300/500) from the 10000 rows
    from sklearn.model_selection import StratifiedShuffleSplit

    idx_all = np.arange(len(X))
    # First: select 2000 rows (stratified) from 10000
    sss_2k = StratifiedShuffleSplit(n_splits=1, train_size=N_TRAIN + N_VAL + N_TEST, random_state=SPLIT_SEED)
    idx_2k, _ = next(sss_2k.split(idx_all, y))
    # Now split the 2000 into 1500 (train+val) and 500 test
    y_2k = y[idx_2k]
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=N_TEST, random_state=SPLIT_SEED)
    train_val_rel, test_rel = next(sss_test.split(idx_2k, y_2k))
    train_val_idx = idx_2k[train_val_rel]
    test_idx = idx_2k[test_rel]
    # Split 1500 into 1200 train, 300 val
    y_tv = y[train_val_idx]
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=N_VAL, random_state=SPLIT_SEED)
    train_rel, val_rel = next(sss_val.split(train_val_idx, y_tv))
    train_idx = train_val_idx[train_rel]
    val_idx = train_val_idx[val_rel]

    # Verify
    assert len(train_idx) == N_TRAIN
    assert len(val_idx) == N_VAL
    assert len(test_idx) == N_TEST
    # Disjoint
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0
    # Stratification check
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        pos = y[idx].mean()
        expected = y.mean()
        if abs(pos - expected) > 0.03:
            warnings.warn(f"{name} positive rate {pos:.3f} deviates from global {expected:.3f}")

    return train_idx, val_idx, test_idx


def _fit_scalers(X_train: np.ndarray) -> tuple[StandardScaler, MinMaxScaler]:
    sc_std = StandardScaler().fit(X_train)
    sc_amp = MinMaxScaler(feature_range=(0.0, np.pi)).fit(X_train)
    return sc_std, sc_amp


def _mutual_info_ranking(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    mi = mutual_info_classif(X_train, y_train, random_state=MI_SEED)
    order = np.argsort(mi)[::-1]
    top8_idx = order[:8]
    return {
        "ordered_names": [FEATURE_NAMES[i] for i in order],
        "ordered_indices": order.tolist(),
        "ordered_scores": mi[order].tolist(),
        "top8_names": [FEATURE_NAMES[i] for i in top8_idx],
        "top8_indices": top8_idx.tolist(),
        "top8_scores": mi[top8_idx].tolist(),
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    X, y = _load_and_clean()
    idx_train, idx_val, idx_test = _stratified_split(X, y)

    X_train, y_train = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]
    X_test, y_test = X[idx_test], y[idx_test]

    sc_std, sc_amp = _fit_scalers(X_train)

    Xtr_std = sc_std.transform(X_train)
    Xva_std = sc_std.transform(X_val)
    Xte_std = sc_std.transform(X_test)

    Xtr_amp = sc_amp.transform(X_train)
    Xva_amp = sc_amp.transform(X_val)
    Xte_amp = sc_amp.transform(X_test)

    mi_info = _mutual_info_ranking(X_train, y_train)

    # Save NPZ with all required arrays
    np.savez(
        NPZ_PATH,
        X_raw=X,
        y_raw=y,
        feature_names=np.array(FEATURE_NAMES, dtype=object),
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        X_train_std=Xtr_std,
        X_val_std=Xva_std,
        X_test_std=Xte_std,
        X_train_amp=Xtr_amp,
        X_val_amp=Xva_amp,
        X_test_amp=Xte_amp,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        split_seed=np.array(SPLIT_SEED),
        mi_seed=np.array(MI_SEED),
    )

    # Save scalers
    with open(SCALERS_PATH, "wb") as f:
        pickle.dump(
            {
                "standard_scaler": sc_std,
                "minmax_scaler_0_pi": sc_amp,
                "train_feature_min": X_train.min(axis=0).tolist(),
                "train_feature_max": X_train.max(axis=0).tolist(),
                "feature_names": FEATURE_NAMES,
            },
            f,
        )

    # Save MI ranking
    with open(TOP8_PATH, "w") as f:
        json.dump(mi_info, f, indent=2)

    print(f"Saved: {NPZ_PATH}, {SCALERS_PATH}, {TOP8_PATH}")
    print(f"Train class balance: {y_train.mean():.3f} stable")
    print(f"Val class balance:   {y_val.mean():.3f} stable")
    print(f"Test class balance:  {y_test.mean():.3f} stable")


if __name__ == "__main__":
    main()
