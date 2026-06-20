from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    DATA_DIR,
    SAMPLE_FRAC,
    TEST_SIZE,
    RANDOM_STATE,
    TARGET_COL,
    MODEL_PATH,
    OUTPUT_DIR,
    DROP_COLS
)
from src.ml_pipeline import (
    load_all_parquets,
    load_uploaded_parquets,
    run_training_pipeline
)
from src.ml_outputs import (
    create_confusion_matrix_outputs,
    create_feature_importance_outputs,
    save_metrics_outputs,
    read_file_bytes,
    close_figures
)


st.set_page_config(
    page_title="IDS Random Forest - CICDDoS2019",
    page_icon="🛡️",
    layout="wide"
)

st.title("IDS Random Forest - CICDDoS2019")
st.caption("Pipeline training, evaluasi, confusion matrix, feature importance, latency, model size, dan sanity check.")

st.sidebar.header("Konfigurasi Data")
source_mode = st.sidebar.radio(
    "Sumber data",
    options=["Upload file .parquet", "Baca folder archive"],
    index=0
)

uploaded_files = None
input_data_dir = str(DATA_DIR)

if source_mode == "Upload file .parquet":
    uploaded_files = st.sidebar.file_uploader(
        "Upload satu atau beberapa file parquet",
        type=["parquet"],
        accept_multiple_files=True
    )
else:
    input_data_dir = st.sidebar.text_input(
        "Folder dataset",
        value=str(DATA_DIR)
    )

st.sidebar.header("Konfigurasi Training")
sample_frac = st.sidebar.number_input(
    "Sample fraction",
    min_value=0.01,
    max_value=1.0,
    value=float(SAMPLE_FRAC),
    step=0.05
)

test_size = st.sidebar.slider(
    "Test size",
    min_value=0.1,
    max_value=0.5,
    value=float(TEST_SIZE),
    step=0.05
)

use_random_state = st.sidebar.checkbox("Gunakan random_state", value=False)
random_state = st.sidebar.number_input(
    "Random state",
    min_value=0,
    max_value=9999,
    value=42,
    step=1,
    disabled=not use_random_state
)
random_state = int(random_state) if use_random_state else RANDOM_STATE

target_col = st.sidebar.text_input("Kolom target", value=TARGET_COL)

model_path = st.sidebar.text_input("Path simpan model", value=str(MODEL_PATH))
output_dir = st.sidebar.text_input("Folder output", value=str(OUTPUT_DIR))

run_button = st.button("Mulai Training", type="primary")

if not run_button:
    st.info("Atur konfigurasi di sidebar, lalu klik Mulai Training.")
    st.stop()

logs = []


def logger(message):
    logs.append(str(message))


try:
    with st.spinner("Memuat dataset dan menjalankan pipeline Random Forest..."):
        if source_mode == "Upload file .parquet":
            df = load_uploaded_parquets(
                uploaded_files=uploaded_files,
                sample_frac=sample_frac,
                random_state=random_state,
                logger=logger
            )
        else:
            df = load_all_parquets(
                data_dir=input_data_dir,
                sample_frac=sample_frac,
                random_state=random_state,
                logger=logger
            )

        result = run_training_pipeline(
            df=df,
            target_col=target_col,
            drop_cols=DROP_COLS,
            test_size=test_size,
            random_state=random_state,
            model_path=model_path,
            logger=logger
        )

        cm_output = create_confusion_matrix_outputs(
            y_test=result["y_test"],
            y_pred=result["y_pred"],
            output_dir=output_dir
        )

        fi_output = create_feature_importance_outputs(
            model=result["model"],
            output_dir=output_dir,
            top_n=20
        )

        saved_outputs = save_metrics_outputs(result, output_dir=output_dir)

    st.success("Training selesai. Output sudah tampil dan otomatis tersimpan.")

    st.subheader("Ringkasan Performa")
    metrics = result["metrics"]

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{metrics['test_accuracy']:.4f}")
    col2.metric("Precision", f"{metrics['test_precision']:.4f}")
    col3.metric("Recall", f"{metrics['test_recall']:.4f}")
    col4.metric("F1-Score", f"{metrics['test_f1']:.4f}")
    col5.metric("ROC-AUC", "Tidak valid" if np.isnan(metrics["roc_auc"]) else f"{metrics['roc_auc']:.4f}")

    st.subheader("Overfitting Check")
    overfit_df = pd.DataFrame([
        {
            "Gap Accuracy Train-Test": metrics["gap_accuracy_train_test"],
            "Gap F1 Train-Test": metrics["gap_f1_train_test"],
            "OOB Score": result["oob_score"],
            "Training Time Seconds": result["train_time"],
            "Model Size MB": result["model_size_mb"]
        }
    ])
    st.dataframe(overfit_df, use_container_width=True)

    st.subheader("Data Split Summary")
    split_summary = result["split_summary"]
    split_df = pd.DataFrame([
        {
            "Jumlah Total Sampel": split_summary["jumlah_total_sampel"],
            "Jumlah Data Latih": split_summary["jumlah_data_latih"],
            "Jumlah Data Uji": split_summary["jumlah_data_uji"],
            "Proporsi Train (%)": split_summary["proporsi_train"],
            "Proporsi Test (%)": split_summary["proporsi_test"],
            "Group Columns": ", ".join(split_summary["group_columns"])
        }
    ])
    st.dataframe(split_df, use_container_width=True)

    st.subheader("Distribusi Target")
    col_dist1, col_dist2 = st.columns(2)
    with col_dist1:
        st.write("Label Asli")
        st.dataframe(result["label_distribution"].rename("count"), use_container_width=True)
    with col_dist2:
        st.write("Target Binary")
        st.dataframe(result["target_distribution"].rename("count"), use_container_width=True)

    st.subheader("Classification Report")
    st.code(result["classification_report"], language="text")

    st.subheader("Confusion Matrix")
    col_cm1, col_cm2 = st.columns([1, 1])
    with col_cm1:
        st.dataframe(cm_output["cm_df"], use_container_width=True)
    with col_cm2:
        st.pyplot(cm_output["fig"])

    st.subheader("Feature Importance")
    col_fi1, col_fi2 = st.columns([1, 1])
    with col_fi1:
        st.dataframe(fi_output["top_feature_importance"], use_container_width=True)
    with col_fi2:
        st.pyplot(fi_output["fig"])

    st.subheader("Latency dan Sanity Check")
    col_lat, col_sanity = st.columns(2)
    with col_lat:
        st.write("Latency")
        st.dataframe(saved_outputs["latency_df"], use_container_width=True)
    with col_sanity:
        st.write("Label Shuffling Test")
        st.dataframe(saved_outputs["sanity_df"], use_container_width=True)
        st.info(result["sanity_metrics"]["interpretation"])

    st.subheader("Download Output")
    download_cols = st.columns(4)

    with download_cols[0]:
        st.download_button(
            "Download Metrics CSV",
            data=read_file_bytes(saved_outputs["metrics_path"]),
            file_name="metrics.csv",
            mime="text/csv"
        )
        st.download_button(
            "Download Confusion Matrix CSV",
            data=read_file_bytes(cm_output["csv_path"]),
            file_name="confusion_matrix.csv",
            mime="text/csv"
        )

    with download_cols[1]:
        st.download_button(
            "Download Confusion Matrix PNG",
            data=read_file_bytes(cm_output["png_path"]),
            file_name="confusion_matrix.png",
            mime="image/png"
        )
        st.download_button(
            "Download Classification Report",
            data=read_file_bytes(saved_outputs["classification_report_path"]),
            file_name="classification_report.txt",
            mime="text/plain"
        )

    with download_cols[2]:
        st.download_button(
            "Download Feature Importance CSV",
            data=read_file_bytes(fi_output["csv_path"]),
            file_name="feature_importance.csv",
            mime="text/csv"
        )
        st.download_button(
            "Download Top 20 Importance CSV",
            data=read_file_bytes(fi_output["top_csv_path"]),
            file_name="top_20_feature_importance.csv",
            mime="text/csv"
        )

    with download_cols[3]:
        st.download_button(
            "Download Feature Importance PNG",
            data=read_file_bytes(fi_output["png_path"]),
            file_name="feature_importance.png",
            mime="image/png"
        )
        st.download_button(
            "Download Model PKL",
            data=read_file_bytes(result["model_path"]),
            file_name="rf_cicddos2019.pkl",
            mime="application/octet-stream"
        )

    st.subheader("Log Pipeline")
    st.text_area("Log", value="\n".join(logs), height=300)

    st.caption(f"Output tersimpan di: {Path(output_dir).resolve()}")

    close_figures(cm_output["fig"], fi_output["fig"])

except Exception as e:
    st.error(f"Terjadi error: {e}")
    if logs:
        st.subheader("Log sebelum error")
        st.text_area("Log", value="\n".join(logs), height=300)
