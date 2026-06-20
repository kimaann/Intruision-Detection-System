import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)


def _log(logger, message):
    if logger is not None:
        logger(str(message))


# -----------------------------
# 2. Load dataset dengan format .parquet
# -----------------------------
def load_all_parquets(data_dir, sample_frac=1.0, random_state=42, logger=None):
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Folder tidak ditemukan: {data_dir}")

    parquet_files = sorted(data_dir.rglob("*.parquet"))

    _log(logger, f"Jumlah file parquet ditemukan: {len(parquet_files)}")
    for f in parquet_files[:20]:
        _log(logger, f"- {f}")

    if not parquet_files:
        raise FileNotFoundError(
            f"Tidak ada file parquet ditemukan di {data_dir}. "
            f"Cek apakah folder dan ekstensi file benar."
        )

    all_dfs = []
    for file in parquet_files:
        try:
            df_part = pd.read_parquet(file)
            df_part.columns = clean_column_names(df_part.columns)

            # Tambahkan asal file untuk kebutuhan split,
            # tetapi nanti dibuang dari fitur agar tidak leakage.
            df_part["source_file"] = file.name

            if 0 < sample_frac < 1.0 and len(df_part) > 1000:
                df_part = df_part.sample(frac=sample_frac, random_state=random_state)

            all_dfs.append(df_part)
            _log(logger, f"Loaded: {file.name} -> {df_part.shape}")

        except Exception as e:
            _log(logger, f"Gagal membaca {file}: {e}")

    if not all_dfs:
        raise ValueError("Semua file parquet gagal dibaca.")

    return pd.concat(all_dfs, ignore_index=True)


def load_uploaded_parquets(uploaded_files, sample_frac=1.0, random_state=42, logger=None):
    if not uploaded_files:
        raise FileNotFoundError("Belum ada file parquet yang diunggah.")

    all_dfs = []
    for uploaded_file in uploaded_files:
        try:
            df_part = pd.read_parquet(uploaded_file)
            df_part.columns = clean_column_names(df_part.columns)

            # Tetap memakai source_file agar struktur split sama dengan kode awal.
            df_part["source_file"] = uploaded_file.name

            if 0 < sample_frac < 1.0 and len(df_part) > 1000:
                df_part = df_part.sample(frac=sample_frac, random_state=random_state)

            all_dfs.append(df_part)
            _log(logger, f"Loaded: {uploaded_file.name} -> {df_part.shape}")

        except Exception as e:
            _log(logger, f"Gagal membaca {uploaded_file.name}: {e}")

    if not all_dfs:
        raise ValueError("Semua file parquet gagal dibaca.")

    return pd.concat(all_dfs, ignore_index=True)


def clean_column_names(columns):
    return (
        pd.Index(columns)
        .astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


# -----------------------------
# 3. Pembersihan awal
# -----------------------------
def clean_initial_dataframe(df, target_col, logger=None):
    df = df.copy()

    df.columns = clean_column_names(df.columns)

    if target_col not in df.columns:
        raise ValueError(
            f"Kolom target '{target_col}' tidak ditemukan. "
            f"Kolom tersedia: {df.columns.tolist()}"
        )

    df[target_col] = df[target_col].astype(str).str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # hapus baris tanpa label
    df.dropna(subset=[target_col], inplace=True)

    # hapus duplikasi
    before_dup = len(df)
    df.drop_duplicates(inplace=True)
    after_dup = len(df)
    _log(logger, f"Duplikat dihapus: {before_dup - after_dup}")

    return df


# -----------------------------
# 4. Binary target
# -----------------------------
def make_binary_target(df, target_col, logger=None):
    df = df.copy()
    df["target"] = (df[target_col].str.upper() != "BENIGN").astype(int)

    label_distribution = df[target_col].value_counts()
    target_distribution = df["target"].value_counts()

    _log(logger, "Distribusi label asli:")
    _log(logger, label_distribution.to_string())

    _log(logger, "Distribusi target binary:")
    _log(logger, target_distribution.to_string())

    if df["target"].nunique() < 2:
        raise ValueError(
            "Data yang terbaca hanya punya satu kelas. "
            "Pastikan kamu memuat file BENIGN dan ATTACK sekaligus, bukan hanya file attack."
        )

    return df, label_distribution, target_distribution


# -----------------------------
# 5. Pisahkan fitur dan target
# -----------------------------
def split_features_target(df, target_col, drop_cols):
    drop_existing = [c for c in drop_cols if c in df.columns]

    X = df.drop(columns=[target_col, "target"] + drop_existing, errors="ignore")
    y = df["target"]

    return X, y, drop_existing


# -----------------------------
# 6. Train-test split
# -----------------------------
def make_groups_for_split(df, logger=None):
    candidate_sets = [
        ["Source IP", "Destination IP", "Destination Port", "Protocol"],
        ["Src IP", "Dst IP", "Dst Port", "Protocol"],
        ["Source IP", "Destination IP", "source_file"],
        ["Src IP", "Dst IP", "source_file"],
        ["source_file"]
    ]

    for cols in candidate_sets:
        available = [c for c in cols if c in df.columns]
        if len(available) >= 2:
            _log(logger, f"Group split menggunakan kolom: {available}")
            return df[available].astype(str).agg("_".join, axis=1), available

    _log(logger, "Warning: group split memakai fallback sederhana.")
    return pd.Series(np.arange(len(df)) // 10, index=df.index), ["fallback_group"]


def split_train_test(df, X, y, test_size, random_state, logger=None):
    groups, group_columns = make_groups_for_split(df, logger=logger)

    split_success = False
    last_error = None

    # Coba beberapa seed agar train dan test sama-sama punya dua kelas
    if random_state is None:
        seeds = [None] * 20
    else:
        seeds = range(random_state, random_state + 20)

    selected_seed = None

    for seed in seeds:
        try:
            gss = GroupShuffleSplit(
                n_splits=1,
                test_size=test_size,
                random_state=seed
            )

            train_idx, test_idx = next(gss.split(X, y, groups=groups))

            X_train = X.iloc[train_idx].copy()
            X_test = X.iloc[test_idx].copy()
            y_train = y.iloc[train_idx].copy()
            y_test = y.iloc[test_idx].copy()

            if y_train.nunique() >= 2 and y_test.nunique() >= 2:
                split_success = True
                selected_seed = seed
                _log(logger, f"Group split berhasil dengan random_state={seed}")
                break

        except Exception as e:
            last_error = e

    if not split_success:
        _log(logger, "Warning: Group split gagal menghasilkan train-test dengan dua kelas.")
        _log(logger, "Fallback ke stratified row split. Hasil ini lebih optimistis.")
        if last_error is not None:
            _log(logger, f"Error terakhir: {last_error}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=random_state
        )

    split_summary = {
        "jumlah_total_sampel": len(X),
        "jumlah_data_latih": len(X_train),
        "jumlah_data_uji": len(X_test),
        "proporsi_train": 100 * len(X_train) / len(X),
        "proporsi_test": 100 * len(X_test) / len(X),
        "group_columns": group_columns,
        "selected_seed": selected_seed,
        "y_train_distribution": y_train.value_counts(),
        "y_test_distribution": y_test.value_counts()
    }

    _log(logger, "Data split summary:")
    _log(logger, f"Jumlah total sampel : {len(X):,}")
    _log(logger, f"Jumlah data latih   : {len(X_train):,}")
    _log(logger, f"Jumlah data uji     : {len(X_test):,}")
    _log(logger, f"Proporsi train/test : {split_summary['proporsi_train']:.1f}% / {split_summary['proporsi_test']:.1f}%")
    _log(logger, "Distribusi y_train:")
    _log(logger, y_train.value_counts().to_string())
    _log(logger, "Distribusi y_test:")
    _log(logger, y_test.value_counts().to_string())

    return X_train, X_test, y_train, y_test, split_summary


# -----------------------------
# 7. Pembersihan Fitur (setelah split untuk hindari bocor)
# -----------------------------
def clean_features_after_split(X_train, X_test, logger=None):
    X_train = X_train.copy()
    X_test = X_test.copy()

    # hapus kolom all-NaN
    all_nan_cols = X_train.columns[X_train.isna().all()].tolist()
    if all_nan_cols:
        X_train.drop(columns=all_nan_cols, inplace=True, errors="ignore")
        X_test.drop(columns=all_nan_cols, inplace=True, errors="ignore")
        _log(logger, f"Kolom all-NaN dibuang: {all_nan_cols}")

    # hapus kolom konstan
    nunique_train = X_train.nunique(dropna=False)
    constant_cols = nunique_train[nunique_train <= 1].index.tolist()
    if constant_cols:
        X_train.drop(columns=constant_cols, inplace=True, errors="ignore")
        X_test.drop(columns=constant_cols, inplace=True, errors="ignore")
        _log(logger, f"Kolom konstan dibuang: {len(constant_cols)}")

    # ubah object yang sebenarnya numerik menjadi numeric
    for col in X_train.columns:
        if X_train[col].dtype == "object":
            converted_train = pd.to_numeric(X_train[col], errors="coerce")
            non_null = X_train[col].notna().sum()

            if non_null > 0 and converted_train.notna().sum() / non_null >= 0.98:
                X_train[col] = converted_train
                X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

    # identifikasi numeric vs categorical berdasarkan data latih
    numeric_cols = X_train.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()

    # buang kolom kategori dengan cardinality terlalu tinggi
    high_card_cols = [c for c in categorical_cols if X_train[c].nunique(dropna=False) > 50]
    if high_card_cols:
        X_train.drop(columns=high_card_cols, inplace=True, errors="ignore")
        X_test.drop(columns=high_card_cols, inplace=True, errors="ignore")
        categorical_cols = [c for c in categorical_cols if c not in high_card_cols]
        _log(logger, f"Kolom high-cardinality dibuang: {high_card_cols}")

    # Finalisasi daftar kolom setelah pembersihan
    numeric_cols = X_train.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()

    _log(logger, f"Jumlah fitur final: {X_train.shape[1]}")
    _log(logger, f"Fitur numerik: {len(numeric_cols)}")
    _log(logger, f"Fitur kategorikal: {len(categorical_cols)}")
    _log(logger, f"Train shape: {X_train.shape}")
    _log(logger, f"Test shape : {X_test.shape}")

    if X_train.shape[1] == 0:
        raise ValueError("Tidak ada fitur tersisa setelah pembersihan.")

    feature_summary = {
        "all_nan_cols": all_nan_cols,
        "constant_cols": constant_cols,
        "high_card_cols": high_card_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "jumlah_fitur_final": X_train.shape[1]
    }

    return X_train, X_test, numeric_cols, categorical_cols, feature_summary


# -----------------------------
# 8. Preprocessing + Model
# -----------------------------
def build_model(numeric_cols, categorical_cols, random_state):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ],
        remainder="drop"
    )

    # PERBAIKAN:
    # Model dibuat lebih konservatif untuk mengurangi overfitting.
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=15,
        min_samples_leaf=8,
        max_features="sqrt",
        class_weight="balanced",
        bootstrap=True,
        oob_score=True,
        random_state=random_state,
        n_jobs=-1
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf)
    ])

    return model


# -----------------------------
# 9. Training
# -----------------------------
def train_model(model, X_train, y_train, logger=None):
    start_train = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start_train

    _log(logger, f"Training selesai dalam {train_time:.2f} detik")

    oob_score = None
    try:
        oob_score = model.named_steps["classifier"].oob_score_
        _log(logger, f"OOB Score: {oob_score:.4f}")
    except Exception:
        pass

    return model, train_time, oob_score


# -----------------------------
# 10. Evaluasi
# -----------------------------
def evaluate_model(model, X_train, X_test, y_train, y_test, logger=None):
    # evaluasi train untuk melihat potensi overfitting
    y_train_pred = model.predict(X_train)

    train_acc = accuracy_score(y_train, y_train_pred)
    train_prec = precision_score(y_train, y_train_pred, zero_division=0)
    train_rec = recall_score(y_train, y_train_pred, zero_division=0)
    train_f1 = f1_score(y_train, y_train_pred, zero_division=0)

    start_pred = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_time = time.perf_counter() - start_pred

    if hasattr(model.named_steps["classifier"], "predict_proba") and y_test.nunique() == 2:
        y_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
    else:
        y_proba = None
        auc = np.nan

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        digits=4,
        zero_division=0
    )

    metrics = {
        "train_accuracy": train_acc,
        "train_precision": train_prec,
        "train_recall": train_rec,
        "train_f1": train_f1,
        "test_accuracy": acc,
        "test_precision": prec,
        "test_recall": rec,
        "test_f1": f1,
        "roc_auc": auc,
        "batch_prediction_time_seconds": pred_time,
        "gap_accuracy_train_test": train_acc - acc,
        "gap_f1_train_test": train_f1 - f1
    }

    _log(logger, "--- Performa di Train Set ---")
    _log(logger, f"Accuracy : {train_acc:.4f}")
    _log(logger, f"Precision: {train_prec:.4f}")
    _log(logger, f"Recall   : {train_rec:.4f}")
    _log(logger, f"F1-Score : {train_f1:.4f}")

    _log(logger, "--- Performa di Test Set ---")
    _log(logger, f"Accuracy : {acc:.4f}")
    _log(logger, f"Precision: {prec:.4f}")
    _log(logger, f"Recall   : {rec:.4f}")
    _log(logger, f"F1-Score : {f1:.4f}")

    if not np.isnan(auc):
        _log(logger, f"ROC-AUC  : {auc:.4f}")
    else:
        _log(logger, "ROC-AUC  : Tidak valid karena y_test hanya memiliki satu kelas")

    _log(logger, f"Batch prediction time (test set): {pred_time:.4f} detik")
    _log(logger, "--- Overfitting Check ---")
    _log(logger, f"Gap Accuracy train-test : {metrics['gap_accuracy_train_test']:.4f}")
    _log(logger, f"Gap F1 train-test       : {metrics['gap_f1_train_test']:.4f}")
    _log(logger, "Classification Report:")
    _log(logger, report)

    return metrics, report, y_train_pred, y_pred, y_proba


# -----------------------------
# 12. Latency per sample
# -----------------------------
def calculate_latency_per_sample(model, X_test, random_state=None, logger=None):
    latency_subset = X_test.sample(n=min(500, len(X_test)), random_state=random_state)

    # batch latency
    start_batch = time.perf_counter()
    _ = model.predict(latency_subset)
    batch_elapsed = time.perf_counter() - start_batch
    avg_batch_latency_ms = (batch_elapsed / len(latency_subset)) * 1000

    # single-sample latency
    single_n = min(100, len(latency_subset))
    single_rows = latency_subset.iloc[:single_n]

    start_single = time.perf_counter()
    for i in range(single_n):
        _ = model.predict(single_rows.iloc[[i]])
    single_elapsed = time.perf_counter() - start_single
    avg_single_latency_ms = (single_elapsed / single_n) * 1000

    latency_metrics = {
        "avg_batch_latency_ms": avg_batch_latency_ms,
        "avg_single_latency_ms": avg_single_latency_ms
    }

    _log(logger, f"Rata-rata batch latency per sample : {avg_batch_latency_ms:.4f} ms")
    _log(logger, f"Rata-rata single inference latency : {avg_single_latency_ms:.4f} ms")

    return latency_metrics


# -----------------------------
# 13. Model size
# -----------------------------
def save_model(model, model_path, logger=None):
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)

    _log(logger, f"Ukuran model tersimpan: {model_size_mb:.2f} MB")
    _log(logger, f"Model disimpan di: {model_path}")

    return model_path, model_size_mb


# -----------------------------
# 15. Sanity check: Label shuffling test
# -----------------------------
def run_label_shuffling_test(preprocessor, X_train, X_test, y_train, y_test, random_state=None, logger=None):
    _log(logger, "--- Sanity Check: Label Shuffling Test ---")

    X_train_reset = X_train.reset_index(drop=True)
    y_train_shuffled = y_train.sample(frac=1, random_state=random_state).reset_index(drop=True)

    shuffle_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=15,
            min_samples_leaf=8,
            max_features="sqrt",
            class_weight="balanced",
            bootstrap=True,
            random_state=random_state,
            n_jobs=-1
        ))
    ])

    shuffle_model.fit(X_train_reset, y_train_shuffled)
    y_shuffle_pred = shuffle_model.predict(X_test)

    if hasattr(shuffle_model.named_steps["classifier"], "predict_proba") and y_test.nunique() == 2:
        y_shuffle_proba = shuffle_model.predict_proba(X_test)[:, 1]
        shuffle_auc = roc_auc_score(y_test, y_shuffle_proba)
    else:
        shuffle_auc = np.nan

    shuffle_acc = accuracy_score(y_test, y_shuffle_pred)
    shuffle_prec = precision_score(y_test, y_shuffle_pred, zero_division=0)
    shuffle_rec = recall_score(y_test, y_shuffle_pred, zero_division=0)
    shuffle_f1 = f1_score(y_test, y_shuffle_pred, zero_division=0)

    if (not np.isnan(shuffle_auc) and shuffle_auc >= 0.90) or shuffle_f1 >= 0.90:
        interpretation = "PERINGATAN: Performa tetap tinggi meskipun label diacak. Ada indikasi leakage serius."
    elif (not np.isnan(shuffle_auc) and shuffle_auc <= 0.65) and shuffle_f1 <= 0.70:
        interpretation = "Aman: performa turun setelah label diacak. Model kemungkinan benar-benar belajar dari fitur."
    else:
        interpretation = "Performa turun sebagian. Perlu cek ulang fitur penting dan skema split."

    sanity_metrics = {
        "accuracy": shuffle_acc,
        "precision": shuffle_prec,
        "recall": shuffle_rec,
        "f1_score": shuffle_f1,
        "roc_auc": shuffle_auc,
        "interpretation": interpretation
    }

    _log(logger, f"Accuracy : {shuffle_acc:.4f}")
    _log(logger, f"Precision: {shuffle_prec:.4f}")
    _log(logger, f"Recall   : {shuffle_rec:.4f}")
    _log(logger, f"F1-Score : {shuffle_f1:.4f}")

    if not np.isnan(shuffle_auc):
        _log(logger, f"ROC-AUC  : {shuffle_auc:.4f}")
    else:
        _log(logger, "ROC-AUC  : Tidak valid")

    _log(logger, "Interpretasi label shuffling:")
    _log(logger, interpretation)

    return sanity_metrics


def run_training_pipeline(
    df,
    target_col,
    drop_cols,
    test_size,
    random_state,
    model_path,
    logger=None
):
    _log(logger, f"Shape gabungan: {df.shape}")

    df = clean_initial_dataframe(df, target_col=target_col, logger=logger)
    df, label_distribution, target_distribution = make_binary_target(df, target_col=target_col, logger=logger)

    X, y, drop_existing = split_features_target(df, target_col=target_col, drop_cols=drop_cols)
    X_train, X_test, y_train, y_test, split_summary = split_train_test(
        df=df,
        X=X,
        y=y,
        test_size=test_size,
        random_state=random_state,
        logger=logger
    )

    X_train, X_test, numeric_cols, categorical_cols, feature_summary = clean_features_after_split(
        X_train=X_train,
        X_test=X_test,
        logger=logger
    )

    model = build_model(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        random_state=random_state
    )

    model, train_time, oob_score = train_model(model, X_train, y_train, logger=logger)

    metrics, report, y_train_pred, y_pred, y_proba = evaluate_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        logger=logger
    )

    latency_metrics = calculate_latency_per_sample(
        model=model,
        X_test=X_test,
        random_state=random_state,
        logger=logger
    )

    model_path, model_size_mb = save_model(
        model=model,
        model_path=model_path,
        logger=logger
    )

    preprocessor = model.named_steps["preprocessor"]
    sanity_metrics = run_label_shuffling_test(
        preprocessor=preprocessor,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        random_state=random_state,
        logger=logger
    )

    return {
        "df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_pred": y_train_pred,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "model": model,
        "model_path": model_path,
        "model_size_mb": model_size_mb,
        "train_time": train_time,
        "oob_score": oob_score,
        "metrics": metrics,
        "classification_report": report,
        "latency_metrics": latency_metrics,
        "sanity_metrics": sanity_metrics,
        "split_summary": split_summary,
        "feature_summary": feature_summary,
        "label_distribution": label_distribution,
        "target_distribution": target_distribution,
        "drop_existing": drop_existing,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols
    }
