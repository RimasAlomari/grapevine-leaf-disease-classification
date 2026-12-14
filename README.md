# Grapevine Leaf Disease Classification

Deep learning-based classification of grapevine leaf images into four classes (Black Rot, ESCA, Leaf Blight and Healthy) using a CNN trained from scratch and a fine-tuned MobileNetV2, with a family-aware data split and a comparison of three models.

This is a group project for the Deep Learning course (CCDS-412) at the University of Jeddah, developed by four undergraduate students (see [Team](#team)).

## Overview

Black Rot, Esca and Leaf Blight can look similar in their early stages, and diagnosis usually depends on manual inspection by someone with experience. We wanted to see how well an image classifier could separate these diseases from a single leaf photo, as a first step toward a simple phone-based check for growers.

The project ran over several milestones:

1. Choosing the dataset and auditing it (class balance, image formats, duplicates).
2. Finding that the dataset's original train/test split leaks related images, and replacing it with a family-aware split.
3. Training a baseline CNN from scratch and analysing its errors.
4. Testing two improvements based on that analysis, comparing all three models, and selecting a final model using the validation set only.

### Objectives

- Build a leakage-controlled train/validation/test split for the dataset.
- Train a simple baseline CNN and identify its main weaknesses.
- Test whether longer training with learning-rate scheduling, and transfer learning with MobileNetV2, reduce those weaknesses.
- Compare the models with the same evaluation procedure and report the limitations of the results.

## Dataset

- **Source:** [Grapevine Disease Dataset (Original)](https://www.kaggle.com/datasets/rm1000/grape-disease-dataset-original) on Kaggle (uploaded by Rajarshi Mandal, listed under CC0: Public Domain; the uploader states it was derived from [another Kaggle dataset](https://www.kaggle.com/datasets/pushpalama/grape-disease)).
- **Size:** 9,027 RGB JPEG images, all 256 × 256 pixels.
- **Labels:** taken from the folder names. They were not checked by a plant pathologist.

The dataset is not included in this repository. Download it from Kaggle to run the notebooks.

| Class | Images |
|---|---:|
| Black Rot | 2,360 |
| ESCA (Black Measles) | 2,400 |
| Healthy | 2,115 |
| Leaf Blight (Isariopsis) | 2,152 |
| **Total** | **9,027** |

## Data leakage and the family-aware split

Many images in the dataset are rotated or flipped copies of the same source photo (for example `..._90deg`, `..._flipLR`). In the split that comes with the dataset, copies of the same photo appear in both the train and test folders. Our filename audit found 1,344 source families on both sides of the original split. Exact-hash checks did not catch this, because a rotation changes the file bytes, but aligned pixel comparisons of selected pairs showed near-identical images. A model evaluated on that split could be tested on rotated copies of leaves it had already seen during training, which would overstate its accuracy.

To address this we discarded the original split and grouped images into **source families**: same class and same file name after removing the export prefix and the augmentation suffix. Whole families were then assigned to train, validation or test (stratified 70/15/15, seed 42), so no family appears in more than one split.

| Split | Images | Source families |
|---|---:|---:|
| Train | 6,322 | 2,843 |
| Validation | 1,349 | 609 |
| Test | 1,356 | 610 |
| **Total** | **9,027** | **4,062** |

The filename rule cannot detect two *different* photos of the same physical leaf. As an extra check, every validation and test family was compared with all training families using 32 × 32 greyscale thumbnails (best of 8 rotations/flips). Families with similarity ≥ 0.90 were flagged as possible re-captures: 24 test families (49 images) and 15 validation families (39 images). They were kept in place so the split did not change, and every model is reported with and without them.

This reduces leakage but does not prove it has been removed. The thumbnail check is a simple screen and cannot catch re-captures under different angles or lighting.

## Preprocessing and augmentation

- Images are kept at their native 256 × 256 size and scaled to [0, 1].
- Labels are encoded as `{Black Rot: 0, ESCA: 1, Healthy: 2, Leaf Blight: 3}`.
- Training images only are randomly flipped (horizontally and vertically) and rotated by multiples of 90°, with a new random draw per image and epoch. Validation and test images are not augmented.
- While rebuilding the pipeline in Milestone 4 we found and fixed a bug from Milestone 3, where every image received the same transformation.

## Models

### Baseline CNN

A small CNN trained from scratch: three Conv2D + MaxPooling blocks (32, 64, 128 filters), global average pooling, a 64-unit dense layer and a 4-class softmax output (101,764 parameters). Adam (lr = 0.001), batch size 32, up to 15 epochs, early stopping on validation loss.

The baseline reached 96.31% test accuracy. Its error analysis showed three weaknesses:

- 32 of its 50 test errors were confusions between Black Rot and ESCA, and ESCA had the lowest recall (0.9311).
- Validation loss was still falling at the 15-epoch limit, so training stopped before convergence.
- Its mistakes suggested it relied on coarse colour, spot density and leaf outline rather than lesion texture.

### Improvement 1: Longer training and learning-rate scheduling

**Why:** the baseline had not converged when training stopped.

**Change:** the same CNN with the same initial weights, trained for up to 50 epochs with `ReduceLROnPlateau` (halve the learning rate after 3 epochs without improvement) and `EarlyStopping` (patience 8, best weights restored).

**Effect:** training stopped at epoch 47 and the best model came from epoch 39. Validation loss fell from 0.1157 to 0.0417 and test errors from 50 to 24. Black Rot ↔ ESCA errors fell from 32 to 15, but this pair was still the largest source of error. Because the extra epochs and the schedule were introduced together, the experiment cannot separate their individual effects.

### Improvement 2: MobileNetV2 transfer learning and fine-tuning

**Why:** the remaining errors pointed to a feature problem rather than a training problem, so we tested whether ImageNet-pretrained features separate Black Rot from ESCA better. MobileNetV2 was chosen over ResNet50 because it is much smaller (about 2.3M vs 23.6M parameters in the convolutional base), faster to train on a T4 GPU and suited to a phone app.

**Change:**
- A `Rescaling(2, offset=-1)` layer maps inputs to [-1, 1], matching `mobilenet_v2.preprocess_input` (checked in the notebook).
- Stage 1: backbone frozen; only a new head (global average pooling, dropout 0.2, softmax) is trained with Adam (lr = 0.001) for up to 10 epochs.
- Stage 2: layers 100 onwards are unfrozen and fine-tuned with Adam (lr = 0.00001) for up to 20 more epochs. Batch normalisation stays in inference mode.

**Effect:** with only the head trained, validation loss reached 0.0427, about what Improvement 1 needed 39 epochs to reach. Fine-tuning brought it to 0.0160. Test errors fell to 10, ESCA recall rose to 0.9972, and Healthy and Leaf Blight had no errors. All 10 remaining errors are Black Rot ↔ ESCA (9 Black Rot predicted as ESCA, 1 the other way).

## Results

All models were evaluated with the same procedure on the same 1,349 validation and 1,356 test images.

| Model | Test Accuracy | Macro F1 | Test errors | Black Rot ↔ ESCA errors | ESCA recall | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 96.31% | 0.9641 | 50 | 32 | 0.9311 | 101,764 |
| Improved CNN (Improvement 1) | 98.23% | 0.9827 | 24 | 15 | 0.9780 | 101,764 |
| MobileNetV2 (Improvement 2) | **99.26%** | **0.9930** | 10 | 10 | 0.9972 | 2,263,108 |

With and without the families flagged as possible re-captures:

| Model | Test accuracy (all 1,356) | Test accuracy (1,307, flagged removed) | Macro F1 (all) | Macro F1 (flagged removed) |
|---|---:|---:|---:|---:|
| Baseline CNN | 96.31% | 96.17% | 0.9641 | 0.9625 |
| Improved CNN | 98.23% | 98.16% | 0.9827 | 0.9819 |
| MobileNetV2 | 99.26% | 99.23% | 0.9930 | 0.9926 |

Removing the flagged images changes test accuracy by at most 0.14 percentage points for any model.

### Confusion matrices (test set)

![Confusion matrices of the three models](results/figures/confusion_matrices_comparison.png)

### Validation curves

![Validation accuracy and loss of the three experiments](results/figures/validation_curves_comparison.png)

More figures and the raw metric files are in [`results/`](results/).

## Final model selection

The final model was chosen using **validation results only**: highest validation macro F1, with validation loss as a tie-breaker. The fine-tuned MobileNetV2 ranked first (validation macro F1 0.9929, accuracy 99.26%, loss 0.0160). Its test results (99.26% accuracy, macro F1 0.9930, 10 errors out of 1,356) are in line with its validation results.

## Repository structure

```text
grapevine-leaf-disease-classification/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_data_analysis_and_preparation.ipynb    # Milestones 2-3: dataset audit, leakage check, first family-aware split
│   ├── 02_baseline_cnn.ipynb                     # Milestone 4: verified split, near-duplicate screen, baseline CNN
│   └── 03_model_improvement_and_comparison.ipynb # Milestone 5: Improvement 1, Improvement 2, comparison, final model
├── docs/
│   ├── project_report.pdf                        # full project report (Milestones 1-5)
│   └── final_presentation.pptx
└── results/
    ├── baseline/        # Milestone 4 metrics, training history, confusion matrix
    ├── comparison/      # Milestone 5 metrics for all three models, histories, confusion matrices
    ├── data_split/      # label mapping
    └── figures/         # training curves, confusion matrices, comparison charts
```

The notebooks are kept as they were run, with their original outputs. Student ID numbers were removed from the published copies of the notebooks, report and presentation.

The trained model files (`.keras`) and the full split manifest are not included. Running the notebooks recreates them (`02_baseline_cnn.ipynb` writes the split manifest).

## Running the notebooks

The notebooks were written for and run on **Google Colab with a T4 GPU** (TensorFlow 2.21.0). They have not been re-run for this repository, and we have not tested them outside Colab.

1. Download the dataset from Kaggle and save the archive as `grape_dataset.zip` in a Google Drive folder named `Deep_Learning_Project/data/`.
2. Open a notebook in Colab, select *Runtime → Change runtime type → T4 GPU*, and run all cells. The notebooks mount Google Drive and use paths under `/content/drive/MyDrive/Deep_Learning_Project/`; change `project_dir` / `zip_path` / `output_dir` if your folder is elsewhere.
3. Run the notebooks in order:
   - `02_baseline_cnn.ipynb` rebuilds the split, writes `Milestone_4/data/split_manifest.csv` and `label_mapping.json`, and trains and saves the baseline model.
   - `03_model_improvement_and_comparison.ipynb` reads those Milestone 4 files (it does not retrain the baseline), then trains both improvements.

Notes:
- Notebooks 02 and 03 check the archive against a SHA-256 checksum of the copy we used (`f3a97c23…a206b12`). A different download of the dataset may not match it, and the cell will stop with an assertion error.
- `01_data_analysis_and_preparation.ipynb` is the earlier exploratory notebook. Some of its counts (for example, 68 "unreadable" Healthy images) came from a faulty copy of the archive and were corrected in Milestone 4; see Section A of the Milestone 4 chapter in the report.
- Results may differ slightly on other hardware or library versions even with the fixed seed.

To install the libraries locally:

```bash
pip install -r requirements.txt
```

## Limitations

- All results describe this Kaggle collection under our family-aware split. They do not show how the model would perform on new field photos, and the model has not been tested on images from Saudi vineyards or any other real-world source.
- Families were identified from file names. The thumbnail screen flagged some possible re-captures, but it cannot catch every photo of the same leaf, so some leakage may remain.
- The test set was used in Milestone 4 to analyse the baseline's errors, and that analysis shaped the two improvement hypotheses. Model selection itself used only the validation set.
- Each experiment was run once with one seed, so we cannot say how much the results vary between runs.
- Labels come from the dataset's folder names and were not verified by an expert.
- The remaining errors are all Black Rot ↔ ESCA confusions. The baseline also made several mistakes with more than 90% confidence, so the softmax confidence alone is not a reliable warning sign.
- This is a course project, not a tested diagnostic tool. Field testing would be needed before any practical use.

## Team

This project was completed jointly by four students, who share equal credit for it.

| Name | GitHub |
|---|---|
| Ghala Alward | [@ghalaalward](https://github.com/ghalaalward) |
| Jody Bokhary | [@judybokhary](https://github.com/judybokhary) |
| Rimas Albahkali | [@RimasFaisal471](https://github.com/RimasFaisal471) |
| Rimas Alomari | [@RimasAlomari](https://github.com/RimasAlomari) |

Course: Deep Learning (CCDS-412), University of Jeddah.

## References

- Mandal, R. *Grapevine Disease Dataset (Original)*. Kaggle. https://www.kaggle.com/datasets/rm1000/grape-disease-dataset-original
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR 2018*. https://arxiv.org/abs/1801.04381
- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A Large-Scale Hierarchical Image Database. *CVPR 2009*.
- Chollet, F., et al. Keras. https://keras.io
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
