# Image Captioning with CLIP and GRU

**Deep Learning Project | Python · PyTorch · Google Colab**

An image-to-text project that combines a pretrained **CLIP ViT-B/32 image encoder** with a **GRU-based language decoder** to generate natural-language captions. The training workflow uses the **Flickr8k** image-caption dataset. A separate demonstration uses a pretrained **BLIP** model to caption uploaded images.

> This repository package contains documentation and sample figures extracted from the project report. The original training notebook, model weights, and dataset are **not included** in this package.

## Project overview

| Component | Implementation |
| --- | --- |
| Dataset | Flickr8k |
| Image encoder | Pretrained CLIP ViT-B/32 (frozen parameters) |
| Caption decoder | Token embeddings → GRU → linear vocabulary projection |
| Framework | PyTorch |
| Environment | Google Colab, Google Drive |
| Extra demo | Pretrained `Salesforce/blip-image-captioning-base` |

## Architecture

```text
Input image
    │
    ▼
CLIP image preprocessing
    │
    ▼
Frozen CLIP (ViT-B/32) encoder
    │
    ▼
Image features
    │
    ▼
GRU caption decoder + word embeddings
    │
    ▼
Vocabulary projection
    │
    ▼
Generated caption
```

The vocabulary builder tokenizes captions and uses the special tokens `PAD`, `SOS`, `EOS`, and `UNK`. The dataset loader converts captions to token IDs and applies CLIP image preprocessing. A custom collate function handles variable-length caption batching.

## Training pipeline

1. Load the Flickr8k image-caption pairs from Google Drive.
2. Build the vocabulary and prepare PyTorch DataLoaders with a **90% / 10% training-validation split**.
3. Extract image features with the frozen CLIP encoder and train the GRU caption decoder using cross-entropy loss.
4. Use automatic mixed precision (AMP), gradient clipping, and early stopping (patience: **5 epochs**).
5. Save the best checkpoint, training/validation loss logs, and loss plots to Google Drive.
6. Generate sample captions for qualitative inspection.

### Engineering considerations

The project report documents troubleshooting of the CLIP dependency installation, Google Drive file paths, and variations in Flickr8k ZIP folder structure. Persistent Drive checkpoints and logs were used to help retain training outputs across Colab session interruptions.

## Example image captions

The following figures are reproduced **from the project report**. The report describes a separate pretrained BLIP image-captioning demonstration, so these examples are shown as illustrative captioning outputs, **not as verified evaluation results for the trained CLIP–GRU model**.

| | |
| --- | --- |
| ![Woman illustration with generated caption](assets/woman_flowers.jpeg) | ![Purple flowers with generated caption](assets/purple_flowers.jpeg) |
| ![Food plate with generated caption](assets/food_plate.jpeg) | ![Watercolor leaves with generated caption](assets/watercolor_leaves.jpeg) |
| ![Living room with generated caption](assets/living_room.jpeg) | ![Green dinosaur with generated caption](assets/green_dinosaur.png) |

## Outputs described in the report

- Trained CLIP + GRU image-captioning model
- Training/validation loss curve and CSV log
- Best model checkpoint
- Generated example captions
- Separate BLIP-based image-captioning demonstration

**Availability:** The report describes these outputs, but the model checkpoints, loss data, and training code were not supplied with this documentation package. No BLEU, CIDEr, or other quantitative captioning scores are claimed.

## Reproducing the project

The original implementation was developed in Google Colab with Python and PyTorch. To reproduce the results, the original notebook or scripts, the Flickr8k dataset and captions, and the relevant dependencies must be provided. This README documents the reported workflow rather than offering an independently verified one-command reproduction.

## Documentation

See [`report.pdf`](report.pdf) for the full project report, including implementation steps, troubleshooting, and example figures.

## Author

**Parnia Parhizi**
