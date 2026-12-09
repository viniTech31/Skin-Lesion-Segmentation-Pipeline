# Skin Lesion Segmentation Pipeline

## Project Description
A skin lesion segmentation pipeline using Contrast Limited Adaptive Histogram Equalization (CLAHE) and Otsu's thresholding.

## Technologies Used
- Python
- OpenCV
- NumPy
- Matplotlib

## Features
- Dermoscopic image loading
- CLAHE-based contrast enhancement
- Otsu thresholding
- Morphological operations
- Skin lesion segmentation
- Segmentation overlay visualization
- Dice coefficient calculation
- Intersection over Union (IoU) evaluation

## Dataset
PH2 Dermoscopic Image Dataset containing three skin lesion images and their corresponding ground-truth masks.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run segmentation:

```bash
python segmentation.py
```

Run evaluation:

```bash
python evaluate.py
```

## Evaluation Results

| Image | Dice Score | IoU Score |
|---|---:|---:|
| IMD002 | 0.9108 | 0.8362 |
| IMD003 | 0.9416 | 0.8896 |
| IMD004 | 0.9111 | 0.8367 |
| Average | 0.9212 | 0.8542 |
