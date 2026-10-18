"""Evaluation: CMC / mAP (Market-1501 protocol), occluded-query evaluation and routing diagnostics."""

import random

import numpy as np
import torch
import torch.nn.functional as F

from .data import apply_nboa_occlusion


def compute_cmc_and_map(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """Standard Market-1501 protocol: gallery images with the same id AND same camera as the
    query are ignored. Returns ({'Rank-1': .., 'Rank-5': .., 'Rank-10': ..}, mAP), in percent."""
    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)
    all_cmc, all_ap, num_valid_q = [], [], 0
    for q_idx in range(len(q_pids)):
        order = indices[q_idx]
        keep = np.invert((g_pids[order] == q_pids[q_idx]) & (g_camids[order] == q_camids[q_idx]))
        raw_cmc = matches[q_idx][keep]
        if not np.any(raw_cmc):
            continue
        cmc = raw_cmc.cumsum()
        cmc[cmc > 1] = 1
        cmc = cmc[:max_rank]
        if len(cmc) < max_rank:  # tiny galleries: pad with the saturated value so rows align
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), constant_values=cmc[-1])
        all_cmc.append(cmc)
        num_valid_q += 1
        ap = (raw_cmc.cumsum() / (np.arange(len(raw_cmc)) + 1.0) * raw_cmc).sum() / raw_cmc.sum()
        all_ap.append(ap)
    assert num_valid_q > 0, "no valid query: every query lacks a cross-camera match in the gallery"
    all_cmc = np.asarray(all_cmc).astype(np.float32).sum(axis=0) / num_valid_q
    ranks = {f"Rank-{k}": float(all_cmc[k - 1]) * 100.0 for k in (1, 5, 10)}
    return ranks, float(np.mean(all_ap)) * 100.0


def _device_of(model):
    return next(model.parameters()).device


@torch.no_grad()
def extract_embeddings(model, loader, device=None, occlude=False):
    """L2-normalised BNNeck embeddings for every image in `loader`."""
    model.eval()
    device = device or _device_of(model)
    feats, pids, cams = [], [], []
    for img, pid, cam, _ in loader:
        img = img.to(device)
        if occlude:
            img = apply_nboa_occlusion(img, pid.numpy())
        feat_bn, _ = model.extract_features(img)
        feats.append(F.normalize(feat_bn.float(), p=2, dim=1))
        pids.extend(pid.numpy())
        cams.extend(cam.numpy())
    return torch.cat(feats), np.array(pids), np.array(cams)


@torch.no_grad()
def evaluate_model(model, q_loader, g_loader, device=None):
    """Clean query / clean gallery evaluation. Pairwise distances are computed on the GPU."""
    q, q_pids, q_cams = extract_embeddings(model, q_loader, device)
    g, g_pids, g_cams = extract_embeddings(model, g_loader, device)
    distmat = torch.cdist(q, g, p=2).cpu().numpy()
    return compute_cmc_and_map(distmat, q_pids, g_pids, q_cams, g_cams)


@torch.no_grad()
def evaluate_occluded_queries(model, q_loader, g_loader, device=None, seed=123):
    """Queries get a synthetic NBOA occlusion (fixed seed, so the same occlusions are used for
    every model you evaluate); the gallery stays clean."""
    state = random.getstate()
    random.seed(seed)
    q, q_pids, q_cams = extract_embeddings(model, q_loader, device, occlude=True)
    random.setstate(state)
    g, g_pids, g_cams = extract_embeddings(model, g_loader, device)
    distmat = torch.cdist(q, g, p=2).cpu().numpy()
    return compute_cmc_and_map(distmat, q_pids, g_pids, q_cams, g_cams)


@torch.no_grad()
def alpha_report(model, loader, device=None, n_batches=20, verbose=True):
    """Routing diagnostics: mean / per-sample spread of alpha_ao on clean vs occluded queries."""
    model.eval()
    device = device or _device_of(model)
    a_clean, a_occ = [], []
    for i, (img, pid, _, _) in enumerate(loader):
        if i >= n_batches:
            break
        img = img.to(device)
        occ = apply_nboa_occlusion(img, pid.numpy())
        a_clean.append(model.extract_features(img)[1].float().cpu())
        a_occ.append(model.extract_features(occ)[1].float().cpu())
    a_clean, a_occ = torch.cat(a_clean), torch.cat(a_occ)
    report = {
        "mean_clean": a_clean.mean().item(),
        "mean_occluded": a_occ.mean().item(),
        "spread_clean": a_clean.std(0).mean().item(),
        "spread_occluded": a_occ.std(0).mean().item(),
        "per_slice_clean": a_clean.mean(0).tolist(),
        "per_slice_occluded": a_occ.mean(0).tolist(),
    }
    if verbose:
        print(f"mean alpha_ao   clean: {report['mean_clean']:.3f} | occluded: {report['mean_occluded']:.3f}")
        print(f"per-sample std  clean: {report['spread_clean']:.3f} | occluded: {report['spread_occluded']:.3f}")
        print("per-slice mean (clean)   :", [round(v, 2) for v in report["per_slice_clean"]])
        print("per-slice mean (occluded):", [round(v, 2) for v in report["per_slice_occluded"]])
    return report
