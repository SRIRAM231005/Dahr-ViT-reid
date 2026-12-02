# DAHR-ViT: Dynamic Adaptive Head Routing for Person Re-Identification

DAHR-ViT is a Vision Transformer approach to person re-identification (ReID). It learns image-specific weights for attention heads so the representation can adapt to each pedestrian image. The project includes original and enhanced training notebooks for Market-1501 and Occluded-DukeMTMC.

## Notebooks

| Notebook | Dataset | Configuration |
|---|---|---|
| [DahrVitMarket](dahr/DahrVitMarket.ipynb) | Market-1501 | Original DAHR-ViT; 30 epochs; P=4, K=4 |
| [DahrVitODuke](dahr/DahrVitODuke.ipynb) | Occluded-DukeMTMC | Original DAHR-ViT; 80 epochs; P=4, K=4 |
| [EnhancedDahrVitMarket](dahr/EnhancedDahrVitMarket.ipynb) | Market-1501 | Enhanced DAHR-ViT; overlapping patches, camera SIE, and mask-guided router supervision; 30 epochs; P=8, K=4 |
| [EnhancedDahrVitODuke](dahr/EnhancedDahrVitODuke.ipynb) | Occluded-DukeMTMC | Enhanced DAHR-ViT; overlapping patches, camera SIE, and mask-guided router supervision; 50 epochs; P=8, K=4 |

The enhanced notebooks use a ViT-Base/16 backbone with 16-pixel patches and stride 12. Each notebook contains its dataset parsing, model, training, and evaluation code.

## Model

The backbone is an ImageNet-pretrained ViT-Base/16. At 256 x 128 input resolution, the original configuration uses a 16 x 8 patch grid; the enhanced stride-12 configuration uses overlapping patches and a 21 x 10 grid.

Each of the 12 Transformer blocks has 12 attention heads and its own lightweight MLP router. For each image, a router predicts 12 gates for the heads in its block. These gates scale the corresponding head outputs before they are combined and passed through the attention output projection. Across the backbone, this gives 12 routers and 144 per-image head gates.

The enhanced configuration adds camera side-information embeddings (SIE) to the CLS and patch tokens. After the final Transformer block, the CLS token provides the global image representation. A BNNeck and identity classifier support training; normalized embeddings are used for retrieval evaluation.

## Occlusion Training and Objectives

NBOA creates a synthetic occlusion by pasting a rectangular patch from a different-identity donor image over the training image. The original identity remains the target label. The enhanced notebooks retain a mask of the pasted region.

Training uses identity classification and batch-hard triplet learning on clean and occluded views, plus anti-occlusion consistency between their final global features. In the enhanced notebooks, a mask-guided router objective is also calculated for each Transformer block: it uses head-response changes and attention overlap with the pasted region to build target head weights, then applies KL divergence between those targets and the router's predicted weights. The per-block router terms are averaged into the total training loss.

The enhanced notebooks use softplus batch-hard triplet loss. The original notebooks use the original margin-based triplet configuration. Training uses P x K identity sampling, AdamW, a warm-up and cosine learning-rate schedule, and automatic mixed precision on CUDA.

## Reported Results

| Variant | Market-1501 mAP | Market-1501 Rank-1 | Occluded-Duke mAP | Occluded-Duke Rank-1 |
|---|---:|---:|---:|---:|
| DAHR-ViT | 87.16% | 94.48% | 57.17% | 66.92% |
| Enhanced DAHR-ViT | 87.29% | 94.45% | 58.21% | 67.65% |

The enhanced run also reached **70.45% Occluded-Duke mAP with k-reciprocal re-ranking**. This is a post-processing result; the table above gives standard retrieval results.

Against the reported reference values, Enhanced DAHR-ViT mAP is **1.09 percentage points above [HEFormer](https://doi.org/10.1109/JSEN.2024.3523475)** on Market-1501 (87.29% vs. 86.20%) and **1.81 points above [FED](https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_Feature_Erasing_and_Diffusion_Network_for_Occluded_Person_Re-Identification_CVPR_2022_paper.pdf)** on Occluded-DukeMTMC (58.21% vs. 56.40%). These are mAP comparisons; Rank-1 results differ.

## Technology

- Python, PyTorch, torchvision, and timm
- ViT-Base/16
- NumPy and Pillow
- Automatic mixed precision (AMP)
- AdamW with warm-up and cosine scheduling
