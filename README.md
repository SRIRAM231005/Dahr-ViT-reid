# DAHR-ViT: Occlusion-Aware Person Re-Identification

DAHR-ViT adapts an ImageNet-pretrained Vision Transformer for pedestrian re-identification on Market-1501. The model learns image-specific weights for attention heads and is trained with identity classification, batch-hard triplet learning, and an anti-occlusion consistency objective.

This README describes the original implementation using ViT-Base/16, Dynamic Adaptive Head Routing, NBOA occlusion augmentation, and AdamW.

## Project Overview

Person re-identification matches images of the same person across different cameras. A model must learn identity features that remain useful when a person's appearance, pose, camera, or visible regions change.

This implementation starts from a pretrained ViT-Base/16, adapts it to Market-1501 pedestrian crops, and adds adaptive routing over the attention heads in every Transformer block. During training, it sees both the original image and an artificially occluded version of that image.

## Model Architecture

### Vision Transformer backbone

The backbone is `vit_base_patch16_224.augreg_in21k_ft_in1k` from `timm`, initialized with pretrained ImageNet weights. Input images are resized to 256 × 128 pixels. With 16 × 16 patches, this produces a 16 × 8 patch grid, in addition to the CLS token.

The ViT-Base/16 backbone contains 12 Transformer blocks. Each block has 12 self-attention heads and a 768-dimensional representation.

The pretrained positional embeddings correspond to the original 224 × 224 grid. The patch positional embeddings are reshaped into a 2D grid and resized with bicubic interpolation to match the 16 × 8 grid. The pretrained CLS positional embedding is retained.

### Dynamic Adaptive Head Routing

Each Transformer block receives its own router. The attention module first computes the usual attention output for each of its 12 heads. The router reads the CLS-token output from those heads and predicts 12 image-specific gates.

The gates rescale their corresponding attention-head outputs before the heads are concatenated and passed through the attention projection. The routed features then continue through the block's residual connections and MLP as usual.

The router's final layer is initialized so that all heads begin with equal weighting. Training then learns how to adjust each head's contribution for each input image. With 12 blocks and 12 heads per block, the model has 12 routers and predicts 144 head gates per image across the full ViT.

### Person embedding and classifier

After the final Transformer block, the normalized CLS token is used as the image feature. A batch-normalization neck and a linear identity classifier are used during training. At evaluation time, the model extracts an L2-normalized embedding for each image; query and gallery embeddings are compared to rank likely identity matches.

## Occlusion Augmentation: NBOA

The original implementation uses NBOA to create an artificial occlusion for each training image:

1. Select a donor image from the same batch with a different person identity.
2. Randomly choose a rectangular patch covering approximately 10–35% of the target image.
3. Paste a randomly selected patch from the donor image into the target image.

The resulting image retains the target identity label. The model receives both the original image and the NBOA-occluded image during training.

## Training Objectives

The training objective combines identity classification, batch-hard triplet loss, and anti-occlusion consistency loss.

### Identity classification loss

The identity classifier predicts the person's training identity for both the clean and occluded views. Label-smoothed cross-entropy is computed for each view and averaged:

```text
L_ID = 0.5 × (CE(clean_logits, identity) + CE(occluded_logits, identity))
```

Label smoothing is set to 0.1. This loss trains the features to classify identities from both unoccluded and occluded images.

### Batch-hard triplet loss

The batch-hard triplet loss is calculated separately for the clean and occluded embeddings, then averaged:

```text
L_triplet = 0.5 × (Triplet(clean_embedding) + Triplet(occluded_embedding))
```

For every sample in a batch, the loss finds the farthest embedding with the same identity (the hardest positive) and the nearest embedding with a different identity (the hardest negative). With margin `m = 0.3`, the per-sample loss is:

```text
max(0, hardest_positive_distance - hardest_negative_distance + m)
```

This objective shapes the embedding space so that images of the same person are closer and images of different people are farther apart.

### Anti-occlusion consistency loss

The consistency term compares the final pre-classifier feature of each occluded image with the corresponding clean-image feature. Both are L2-normalized, and the clean feature is detached from gradient computation:

```text
L_AO = mean(1 - cosine_similarity(clean_feature, occluded_feature))
```

This encourages an artificial occlusion to preserve the person's overall representation. The clean feature acts as the target for this comparison.

### Combined objective

The total loss is:

```text
L_total = L_ID + L_triplet + 0.5 × L_AO
```

The anti-occlusion consistency weight is `W_AO = 0.5`.

## Dataset Preparation

Use the official Market-1501 train, query, and gallery splits. The extracted dataset should contain:

```text
Market-1501-v15.09.15/
├── bounding_box_train/
├── query/
└── bounding_box_test/
```

The training split is used to learn the model. Query and gallery splits are used for retrieval evaluation. Set `DATA_ROOT` in the notebook to the directory containing these three folders.

## Training Configuration

The original Market-1501 experiment uses the following key settings:

| Setting | Value |
|---|---:|
| Backbone | ViT-Base/16, pretrained |
| Input size | 256 × 128 |
| Epochs for the reported run | 50 |
| Identities per batch (`P`) | 4 |
| Images per identity (`K`) | 4 |
| Batch size | 16 |
| Triplet margin | 0.3 |
| Anti-occlusion loss weight | 0.5 |
| Label smoothing | 0.1 |

## Optimizer and Learning-Rate Schedule

The model is optimized with AdamW. Separate learning rates are used for the pretrained backbone, the routers, and the re-identification head:

| Parameter group | Learning rate |
|---|---:|
| ViT backbone | `1.5e-5` |
| Routers | `2e-4` |
| Batch-normalization neck and identity classifier | `3e-4` |

Weight decay is `1e-4`. The schedule uses a 3-epoch linear warm-up followed by cosine decay. Automatic mixed precision is enabled on CUDA, and gradient norms are clipped to 5.0.

## Training and Evaluation

Training uses the official Market-1501 training split and evaluates retrieval on its query and gallery splits. For every training image, the model processes both the clean image and its NBOA-occluded view. The optimizer updates the pretrained backbone, routers, and re-identification head using their configured learning rates. Mixed precision is used on CUDA, with gradient clipping to stabilize updates.

Evaluation extracts normalized embeddings for query and gallery images. Gallery entries with the same identity and camera as the query are excluded before ranking. The notebook reports:

- **mAP:** mean average precision over valid queries.
- **Rank-1:** percentage of queries whose first valid retrieved match has the same identity.
- **Rank-5:** percentage of queries with a correct match among the first five valid results.

## Market-1501 Results

The original implementation reached **87.4% mAP (+1.7% over the baseline models with ViT-Base/16), 94.7% Rank-1, and 98.4% Rank-5**.

## Tech Stack

- Python
- PyTorch and torchvision
- `timm`
- Vision Transformer (ViT-Base/16)
- Automatic Mixed Precision (AMP)
