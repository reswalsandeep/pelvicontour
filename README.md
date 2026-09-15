# PelviContour

Automatic bladder and small bowel contouring on pelvic CT, built as a feasibility study for organ-at-risk (OAR) delineation in gynecological brachytherapy.

> **Research prototype, not for clinical use.** The model was trained and tested on TotalSegmentator labels rather than clinician-drawn brachytherapy contours, and it has not been clinically validated.

<!-- After deploying the app, add: **Live demo:** https://YOUR-APP.streamlit.app (please don't upload identifiable patient data) -->
<!-- Add a screenshot of the app here, e.g. ![PelviContour app](docs/screenshot.png) -->

## Background

In gynecological brachytherapy, the organs at risk are contoured on a planning CT taken with the applicator in place, and the patient often waits with the applicator inserted until the plan is ready. Manual contouring is one of the slower steps in that process. PelviContour explores whether a 3D segmentation model can give clinicians a first draft of the bladder and small bowel contours to review and correct.

## What it does

- Segments the bladder and small bowel on pelvic CT with a 3D U-Net (PyTorch + MONAI)
- Shows the predicted masks over an uploaded CT (`.nii` or `.nii.gz`) in a Streamlit app, slice by slice
- Estimates the contouring time and cost a department could save, from the caseload, contouring times and staff cost entered in the app

## Results

Mean Dice on 5 held-out CT scans:

| Organ       | Dice |
|-------------|------|
| Bladder     | 0.68 |
| Small bowel | 0.55 |

The 5 scans weren't used for training or for choosing the checkpoint, but they come from the same dataset as the training scans. So the scores show how well the model learned the TotalSegmentator labels, not how it would do on real brachytherapy planning CTs (see [Limitations](#limitations)). Small bowel scores lower because its loops vary a lot in shape, position and gas content between patients.

## Data

No suitable public dataset of brachytherapy planning CTs with OAR contours was available, so the model was trained on CT scans and masks from [TotalSegmentator-CT-Lite](https://huggingface.co/datasets/YongchengYAO/TotalSegmentator-CT-Lite), a repackaged version of the TotalSegmentator dataset (CC BY 4.0).

- The first 80 scans (by file name) were checked, and a scan was kept if its mask contained bladder or small bowel. The first 50 that qualified were used.
- Labels: 0 = background, 1 = bladder (TotalSegmentator's `urinary_bladder`), 2 = small bowel (`small_bowel`). Colon and duodenum are not included.
- Split: 45 scans for training, 5 held out for evaluation.

## Method

- **Preprocessing:** RAS orientation, resampling to 1.5 × 1.5 × 2.0 mm, and an HU window of -200 to 300 scaled to the range 0 to 1. During training and evaluation, scans are also cropped to remove the air around the body.
- **Model:** MONAI `UNet` with channels 16, 32, 64, 128, 256, stride 2 between levels, `num_res_units=2`, batch norm and 3 output classes.
- **Training:** random 64³ patches, 2 per scan, each centered on an organ voxel or a background voxel with equal probability. Batch size 2, Dice + cross-entropy loss, Adam (learning rate 1e-4), 150 epochs. The checkpoint with the lowest training loss was kept.
- **Inference:** sliding-window inference over the whole volume with 64³ windows.

## Run it locally

```bash
git clone https://github.com/reswalsandeep/pelvicontour.git
cd pelvicontour
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL that Streamlit prints and upload a pelvic CT in NIfTI format. The trained weights (`models/best_model_v2.pth`, about 18 MB) are included in the repo.

## Training

Training needs a GPU and was done in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/reswalsandeep/pelvicontour/blob/main/notebooks/PelviContour_Training.ipynb)

On the first run the notebook downloads the data and saves the prepared scans to Google Drive. It then trains the model and evaluates it on the 5 held-out scans.

## Project structure

```
pelvicontour/
├── app.py                          # Streamlit app
├── requirements.txt
├── src/
│   ├── model.py                    # model architecture and checkpoint loading
│   ├── inference.py                # preprocessing and sliding-window inference
│   └── cost_model.py               # time/cost calculator
├── models/
│   └── best_model_v2.pth           # trained weights
├── notebooks/
│   └── PelviContour_Training.ipynb # training notebook (Colab, GPU)
└── .streamlit/
    └── config.toml
```

## Limitations

- Training and test labels come from TotalSegmentator, not from contours drawn by clinicians for brachytherapy planning.
- Only bladder and small bowel are segmented. The rectum and sigmoid colon, which are also organs at risk in gynecological brachytherapy, aren't covered.
- The test set is 5 scans from the same source as the training data. There's no independent or external test set yet.
- Real planning CTs are taken with the applicator in place, which can cause streak artifacts and shift the bladder and bowel. The training scans have no applicators, so performance on real planning scans is unknown.
- The time and cost estimates are only as good as the numbers entered in the app.

## Acknowledgments

- Training data: the TotalSegmentator dataset ([Wasserthal et al., *Radiology: Artificial Intelligence*, 2023](https://doi.org/10.1148/ryai.230024)), via the [TotalSegmentator-CT-Lite](https://huggingface.co/datasets/YongchengYAO/TotalSegmentator-CT-Lite) release on Hugging Face
- [MONAI](https://monai.io), which the model, training and inference code are built on
