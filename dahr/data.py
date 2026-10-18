"""Datasets, samplers, transforms and occlusion augmentation for Market-1501-style Re-ID data."""

import glob
import os
import random
from collections import defaultdict

import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, Sampler

IMG_PATTERN = "*.[jJ][pP][gG]"


def parse_reid_filename(filename):
    """Parse a Market-1501 / DukeMTMC-reID filename into (person_id, camera_id).

    Market: 0002_c1s1_000451_03.jpg
    Duke:   0001_c2_f0046182.jpg
    Junk images (person id -1) return (-1, -1) and are skipped by the dataset.
    """
    base = os.path.basename(filename)
    parts = base.split("_")
    if len(parts) < 2:
        return -1, -1
    try:
        pid = int(parts[0])
        cam = int(parts[1][1]) if "c" in parts[1] else int(parts[1])
        return pid, cam
    except (ValueError, IndexError):
        return -1, -1


def find_reid_dirs(root):
    """Locate the train / query / gallery folders anywhere under `root`."""
    train_dir = query_dir = gallery_dir = None
    for r, dirs, _ in os.walk(root):
        for d in sorted(dirs):
            name = d.lower()
            if name in ("bounding_box_train", "train") and train_dir is None:
                train_dir = os.path.join(r, d)
            elif name == "query" and query_dir is None:
                query_dir = os.path.join(r, d)
            elif name in ("bounding_box_test", "gallery", "test") and gallery_dir is None:
                gallery_dir = os.path.join(r, d)
    if not (train_dir and query_dir and gallery_dir):
        raise FileNotFoundError(
            f"Could not find bounding_box_train / query / bounding_box_test under '{root}'. "
            f"Found: train={train_dir}, query={query_dir}, gallery={gallery_dir}"
        )
    return train_dir, query_dir, gallery_dir


def list_images(directory):
    return sorted(glob.glob(os.path.join(directory, IMG_PATTERN)))


class ReIDDataset(Dataset):
    """Returns (image, pid, camid, path). Training pids are remapped to 0..N-1."""

    def __init__(self, img_paths, transform=None, is_train=False):
        self.transform = transform
        self.samples = []
        pids = set()
        for path in img_paths:
            pid, cam = parse_reid_filename(path)
            if pid < 0:
                continue
            self.samples.append((str(path), pid, cam))
            pids.add(pid)
        if is_train:
            self.pid_map = {pid: idx for idx, pid in enumerate(sorted(pids))}
            self.samples = [(p, self.pid_map[pid], cam) for p, pid, cam in self.samples]
            self.num_classes = len(self.pid_map)
        else:
            self.num_classes = len(pids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, pid, cam = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, pid, cam, path


class PKSampler(Sampler):
    """P identities x K images per batch, for a fixed number of batches per epoch."""

    def __init__(self, samples, p=16, k=4, batches_per_epoch=200):
        self.p, self.k = p, k
        self.batches_per_epoch = batches_per_epoch
        self.pid_to_indices = defaultdict(list)
        for idx, (_, pid, _) in enumerate(samples):
            self.pid_to_indices[pid].append(idx)
        self.pids = list(self.pid_to_indices.keys())

    def __iter__(self):
        for _ in range(self.batches_per_epoch):
            selected_pids = random.sample(self.pids, self.p)
            for pid in selected_pids:
                indices = self.pid_to_indices[pid]
                yield from random.choices(indices, k=self.k)

    def __len__(self):
        return self.batches_per_epoch * (self.p * self.k)


def build_transforms(height=256, width=128, is_train=True):
    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if is_train:
        return T.Compose([
            T.Resize((height, width), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
            T.Pad(10),
            T.RandomCrop((height, width)),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0),
            T.ToTensor(),
            norm,
        ])
    return T.Compose([
        T.Resize((height, width), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        norm,
    ])


def apply_nboa_occlusion(images, pids, area_ratio_range=(0.1, 0.4), aspect_ratio_range=(0.3, 3.3)):
    """Nonsemantic Blockwise Occlusion Augmentation.

    For every image in the batch, a random rectangular block is cut from a *different*
    identity's image in the same batch and pasted at a random location.
    `images`: float tensor [B, C, H, W]; `pids`: array-like of length B. Returns a new tensor.
    """
    B, C, H, W = images.shape
    occluded = images.clone()
    for i in range(B):
        diff_ids = [j for j in range(B) if pids[j] != pids[i]] or [j for j in range(B) if j != i]
        src_idx = random.choice(diff_ids)
        target_area = random.uniform(*area_ratio_range) * (H * W)
        aspect_ratio = random.uniform(*aspect_ratio_range)
        h_occ = min(max(int(round((target_area * aspect_ratio) ** 0.5)), 16), H - 10)
        w_occ = min(max(int(round((target_area / aspect_ratio) ** 0.5)), 16), W - 10)
        y1_dst = random.randint(0, H - h_occ)
        x1_dst = random.randint(0, W - w_occ)
        y1_src = random.randint(0, H - h_occ)
        x1_src = random.randint(0, W - w_occ)
        occluded[i, :, y1_dst:y1_dst + h_occ, x1_dst:x1_dst + w_occ] = \
            images[src_idx, :, y1_src:y1_src + h_occ, x1_src:x1_src + w_occ]
    return occluded
