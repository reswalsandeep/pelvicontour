"""
PelviContour - AI-Assisted Organ-at-Risk Contouring for Radiotherapy Planning

Streamlit app: upload a pelvic CT scan (NIfTI), run the trained 3D U-Net,
view predicted bladder/bowel contours slice-by-slice, and estimate
department-level time/cost impact of adopting AI-assisted contouring.
"""

import os
import tempfile

import numpy as np
import torch
import matplotlib.pyplot as plt
import streamlit as st

from src.model import load_trained_model, CLASS_NAMES
from src.inference import run_inference, voxel_counts
from src.cost_model import CostInputs, estimate_impact

MODEL_PATH = os.path.join("models", "best_model_v2.pth")

st.set_page_config(page_title="PelviContour", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(MODEL_PATH, device)
    return model, device


def overlay_figure(img_slice, pred_slice, title):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img_slice.T, cmap="gray", origin="lower")
    masked = np.ma.masked_where(pred_slice.T == 0, pred_slice.T)
    ax.imshow(masked, cmap="autumn", origin="lower", alpha=0.5, vmin=1, vmax=2)
    ax.set_title(title)
    ax.axis("off")
    return fig


def main():
    st.title("PelviContour")
    st.caption(
        "AI-assisted bladder and bowel contouring for gynecological "
        "brachytherapy planning - 3D U-Net (PyTorch/MONAI), trained as a "
        "TotalSegmentator-proxy study."
    )

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model checkpoint not found at `{MODEL_PATH}`. "
            "Make sure best_model_v2.pth is committed into the models/ folder."
        )
        st.stop()

    tab1, tab2, tab3 = st.tabs(["Contour a CT scan", "Model performance", "Time & cost impact"])

    # ---------------- Tab 1: contouring ----------------
    with tab1:
        st.subheader("Upload a pelvic CT scan")
        st.write(
            "Upload a NIfTI file (`.nii` or `.nii.gz`). The scan is processed "
            "entirely in this session and is not stored."
        )
        uploaded = st.file_uploader("CT scan", type=["nii", "gz"])

        if uploaded is not None:
            suffix = ".nii.gz" if uploaded.name.endswith(".gz") else ".nii"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name

            with st.spinner("Running inference..."):
                model, device = get_model()
                pred_volume, image_volume = run_inference(model, tmp_path, device)

            os.unlink(tmp_path)

            counts = voxel_counts(pred_volume)
            bladder_voxels = counts.get(1, 0)
            bowel_voxels = counts.get(2, 0)

            col1, col2 = st.columns(2)
            col1.metric("Predicted bladder voxels", f"{bladder_voxels:,}")
            col2.metric("Predicted bowel voxels", f"{bowel_voxels:,}")

            if bladder_voxels == 0 and bowel_voxels == 0:
                st.warning(
                    "No bladder or bowel voxels were predicted for this scan. "
                    "This can happen if the scan's field of view, orientation, "
                    "or anatomy differs substantially from the training data."
                )

            # Pick the slice with the most bladder pixels for the main preview
            bladder_per_slice = (pred_volume == 1).sum(axis=(0, 1))
            default_slice = int(np.argmax(bladder_per_slice)) if bladder_per_slice.max() > 0 else pred_volume.shape[-1] // 2

            slice_idx = st.slider(
                "Slice", 0, pred_volume.shape[-1] - 1, default_slice
            )

            fig = overlay_figure(
                image_volume[:, :, slice_idx],
                pred_volume[:, :, slice_idx],
                f"Slice {slice_idx} - bladder & bowel overlay",
            )
            st.pyplot(fig)
            st.caption("Overlay: predicted bladder/bowel contours in orange over the CT slice.")

    # ---------------- Tab 2: model performance ----------------
    with tab2:
        st.subheader("Held-out test performance")
        col1, col2 = st.columns(2)
        col1.metric("Bladder Dice", "0.68")
        col2.metric("Bowel Dice", "0.55")
        st.write(
            "The model was trained on TotalSegmentator-derived pelvic CT masks "
            "as a proxy for brachytherapy-specific organ-at-risk segmentation, "
            "in the absence of a public brachytherapy-specific dataset. "
            "Performance was benchmarked against published clinical bladder/bowel "
            "auto-contouring literature to characterize the domain gap between "
            "this proxy-trained model and models trained on true clinical "
            "brachytherapy data."
        )
        st.write(
            "**Why bowel Dice is lower:** bowel is a discontinuous, highly "
            "variable structure across patients (loops, gas, filling state), "
            "which is a well-documented challenge in the OAR auto-segmentation "
            "literature, not unique to this model."
        )

    # ---------------- Tab 3: cost/time impact ----------------
    with tab3:
        st.subheader("Estimate department-level time & cost impact")
        st.write(
            "Adjust these assumptions for your own department to see the "
            "potential capacity gain from AI-assisted contouring."
        )

        c1, c2, c3 = st.columns(3)
        patients_per_week = c1.number_input("Patients contoured per week", 1, 500, 20)
        manual_minutes = c2.number_input("Manual contouring time per case (min)", 1, 180, 25)
        review_minutes = c3.number_input("AI-review/edit time per case (min)", 0, 180, 8)

        c4, c5 = st.columns(2)
        hourly_rate = c4.number_input("Loaded hourly cost (₹/hr)", 1.0, 100000.0, 800.0)
        weeks_per_year = c5.number_input("Working weeks per year", 1, 52, 48)

        results = estimate_impact(CostInputs(
            patients_per_week=int(patients_per_week),
            manual_minutes_per_case=int(manual_minutes),
            ai_review_minutes_per_case=int(review_minutes),
            hourly_rate=float(hourly_rate),
            weeks_per_year=int(weeks_per_year),
        ))

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Time reduction per case", f"{results.percent_time_reduction:.0f}%")
        m2.metric("Hours saved / week", f"{results.hours_saved_per_week:.1f}")
        m3.metric("Hours saved / year", f"{results.hours_saved_per_year:,.0f}")

        m4, m5 = st.columns(2)
        m4.metric("Cost saved / week", f"₹{results.cost_saved_per_week:,.0f}")
        m5.metric("Cost saved / year", f"₹{results.cost_saved_per_year:,.0f}")

        st.caption(
            "These are planning-level estimates based on user-adjustable "
            "assumptions, not a validated financial or clinical model."
        )


if __name__ == "__main__":
    main()
