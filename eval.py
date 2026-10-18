"""Evaluate a trained DAHR-ViT checkpoint on Market-1501.

Example:
    python eval.py --data-root /path/to/Market-1501-v15.09.15 --checkpoint checkpoints/best.pth
    python eval.py --data-root ... --checkpoint checkpoints/best.pth --occluded --alpha-report
"""

import argparse

import torch
from torch.utils.data import DataLoader

from dahr.data import ReIDDataset, build_transforms, find_reid_dirs, list_images
from dahr.evaluate import alpha_report, evaluate_model, evaluate_occluded_queries
from dahr.model import DAHR_ViT


def main():
    p = argparse.ArgumentParser(description="Evaluate a DAHR-ViT checkpoint")
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True, help="state_dict saved by train.py (best.pth or the model in last.pth)")
    p.add_argument("--backbone", default="vit_base_patch16_224")
    p.add_argument("--num-heads", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--occluded", action="store_true", help="also evaluate with synthetically occluded queries")
    p.add_argument("--alpha-report", action="store_true", help="print routing-weight statistics")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, query_dir, gallery_dir = find_reid_dirs(args.data_root)
    tf = build_transforms(is_train=False)
    query_set = ReIDDataset(list_images(query_dir), tf)
    gallery_set = ReIDDataset(list_images(gallery_dir), tf)
    kw = dict(batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
              pin_memory=device.type == "cuda")
    query_loader, gallery_loader = DataLoader(query_set, **kw), DataLoader(gallery_set, **kw)

    state = torch.load(args.checkpoint, map_location=device)
    if "model" in state and "classifier.weight" not in state:  # a full training checkpoint (last.pth)
        state = state["model"]
    num_classes = state["classifier.weight"].shape[0]
    model = DAHR_ViT(num_classes=num_classes, backbone_name=args.backbone,
                     pretrained=False, num_heads=args.num_heads).to(device)
    model.load_state_dict(state)
    model.eval()

    cmc, mAP = evaluate_model(model, query_loader, gallery_loader, device)
    print(f"CLEAN queries    : mAP {mAP:.2f}% | Rank-1 {cmc['Rank-1']:.2f}% | "
          f"Rank-5 {cmc['Rank-5']:.2f}% | Rank-10 {cmc['Rank-10']:.2f}%")

    if args.occluded:
        cmc_o, map_o = evaluate_occluded_queries(model, query_loader, gallery_loader, device)
        print(f"OCCLUDED queries : mAP {map_o:.2f}% | Rank-1 {cmc_o['Rank-1']:.2f}% | "
              f"Rank-5 {cmc_o['Rank-5']:.2f}% | Rank-10 {cmc_o['Rank-10']:.2f}%")

    if args.alpha_report:
        alpha_report(model, query_loader, device)


if __name__ == "__main__":
    main()
