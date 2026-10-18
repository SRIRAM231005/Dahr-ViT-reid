"""Train DAHR-ViT on Market-1501 (or any Market-style dataset).

Example:
    python train.py --data-root /path/to/Market-1501-v15.09.15 --epochs 30
"""

import argparse
import math
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from dahr.data import (PKSampler, ReIDDataset, apply_nboa_occlusion, build_transforms,
                       find_reid_dirs, list_images)
from dahr.evaluate import evaluate_model
from dahr.losses import (CrossEntropyLabelSmooth, anti_occlusion_loss, batch_hard_triplet_loss,
                         route_balance_loss)
from dahr.model import DAHR_ViT


def parse_args():
    p = argparse.ArgumentParser(description="Train DAHR-ViT for person re-identification")
    p.add_argument("--data-root", required=True, help="folder containing bounding_box_train / query / bounding_box_test")
    p.add_argument("--output-dir", default="checkpoints")
    p.add_argument("--backbone", default="vit_base_patch16_224")
    p.add_argument("--no-pretrained", action="store_true", help="do not load ImageNet weights")
    p.add_argument("--num-heads", type=int, default=12)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--batch-p", type=int, default=16, help="identities per batch")
    p.add_argument("--batch-k", type=int, default=4, help="images per identity")
    p.add_argument("--backbone-lr", type=float, default=1.5e-4)
    p.add_argument("--head-lr", type=float, default=3.5e-4, help="LR for router, BNNeck and classifier")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lambda-ao", type=float, default=1.0, help="anti-occlusion consistency weight")
    p.add_argument("--lambda-route", type=float, default=0.1, help="routing balance weight")
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-resume", action="store_true", help="ignore an existing last.pth and start fresh")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if use_cuda else 'CPU'})")

    # ---------------- data ----------------
    train_dir, query_dir, gallery_dir = find_reid_dirs(args.data_root)
    train_set = ReIDDataset(list_images(train_dir), build_transforms(is_train=True), is_train=True)
    query_set = ReIDDataset(list_images(query_dir), build_transforms(is_train=False))
    gallery_set = ReIDDataset(list_images(gallery_dir), build_transforms(is_train=False))

    batch_size = args.batch_p * args.batch_k
    batches_per_epoch = max(1, len(train_set) // batch_size)
    nw = args.num_workers
    train_loader = DataLoader(
        train_set, batch_size=batch_size,
        sampler=PKSampler(train_set.samples, p=args.batch_p, k=args.batch_k, batches_per_epoch=batches_per_epoch),
        num_workers=nw, pin_memory=use_cuda, persistent_workers=nw > 0)
    query_loader = DataLoader(query_set, batch_size=128, shuffle=False, num_workers=nw, pin_memory=use_cuda)
    gallery_loader = DataLoader(gallery_set, batch_size=128, shuffle=False, num_workers=nw, pin_memory=use_cuda)
    print(f"{train_set.num_classes} train IDs | {len(train_set)} train images | {len(query_set)} query | "
          f"{len(gallery_set)} gallery | {batches_per_epoch} batches/epoch")

    # ---------------- model / optimiser ----------------
    model = DAHR_ViT(num_classes=train_set.num_classes, backbone_name=args.backbone,
                     pretrained=not args.no_pretrained, num_heads=args.num_heads).to(device)

    head_prefixes = ("bnneck", "classifier", "head_router")
    backbone_params = [p for n, p in model.named_parameters()
                       if p.requires_grad and not n.startswith(head_prefixes)]
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and n.startswith(head_prefixes)]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.backbone_lr},
         {"params": head_params, "lr": args.head_lr}],
        weight_decay=args.weight_decay)

    def lr_lambda(epoch):  # linear warmup, then cosine decay
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / float(args.warmup_epochs)
        progress = float(epoch - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion_id = CrossEntropyLabelSmooth(train_set.num_classes, epsilon=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_last = os.path.join(args.output_dir, "last.pth")
    ckpt_best = os.path.join(args.output_dir, "best.pth")

    start_epoch, best_map, last_map, last_r1 = 1, 0.0, 0.0, 0.0
    if os.path.exists(ckpt_last) and not args.no_resume:
        ck = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_map = ck["epoch"] + 1, ck["best_map"]
        print(f"Resumed from epoch {ck['epoch']} (best mAP so far {best_map:.2f}%)")

    # ---------------- train ----------------
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        stats, n = defaultdict(float), 0

        for images_ori, pids, _, _ in train_loader:
            images_ori = images_ori.to(device, non_blocking=True)
            pids = pids.to(device, non_blocking=True)
            images_occ = apply_nboa_occlusion(images_ori, pids.cpu().numpy())

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_cuda):
                out = model(images_ori, images_occ)

            # losses are computed in fp32 for stability
            loss_id = criterion_id(out["logits_ori"].float(), pids)
            loss_tri = batch_hard_triplet_loss(out["emb_ori"].float(), pids, margin=0.3)
            loss_ao = anti_occlusion_loss(out["f_occ_ao"], out["f_ori_ao"])
            loss_route = route_balance_loss(out["alpha_ao_ori"], out["alpha_ao_occ"])
            loss = loss_id + loss_tri + args.lambda_ao * loss_ao + args.lambda_route * loss_route

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            stats["loss"] += loss.item()
            stats["id"] += loss_id.item()
            stats["tri"] += loss_tri.item()
            stats["ao"] += loss_ao.item()
            stats["route"] += loss_route.item()
            stats["a_ori"] += out["alpha_ao_ori"].float().mean().item()
            stats["a_occ"] += out["alpha_ao_occ"].float().mean().item()
            stats["a_std"] += out["alpha_ao_ori"].float().std(dim=0).mean().item()
            n += 1

        scheduler.step()
        s = {k: v / n for k, v in stats.items()}
        msg = (f"Epoch [{epoch:02d}/{args.epochs}] loss {s['loss']:.4f} (id {s['id']:.3f} tri {s['tri']:.3f} "
               f"ao {s['ao']:.3f} route {s['route']:.4f}) | alpha clean {s['a_ori']:.3f} occ {s['a_occ']:.3f} "
               f"spread {s['a_std']:.3f} | lr {optimizer.param_groups[1]['lr']:.2e} | {(time.time() - t0) / 60:.1f} min")

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            cmc, mAP = evaluate_model(model, query_loader, gallery_loader, device)
            last_map, last_r1 = mAP, cmc["Rank-1"]
            print(msg + f" | mAP {mAP:.2f}% | R1 {cmc['Rank-1']:.2f}% | R5 {cmc['Rank-5']:.2f}%")
            if mAP > best_map:
                best_map = mAP
                torch.save(model.state_dict(), ckpt_best)
                print(f"  --> saved new best checkpoint (mAP {best_map:.2f}%)")
        else:
            print(msg)

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_map": best_map}, ckpt_last)

    print(f"\nDone. Best mAP {best_map:.2f}% | final-epoch mAP {last_map:.2f}% / Rank-1 {last_r1:.2f}%")


if __name__ == "__main__":
    main()
