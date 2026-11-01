"""COLMAP dataset + train ray iterator — independent of radfoam data_loader."""

from __future__ import annotations

import os
from argparse import Namespace
from typing import Iterator, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def _get_cam_ray_dirs(camera) -> torch.Tensor:
    x = np.arange(camera.width, dtype=np.float32) + 0.5
    y = np.arange(camera.height, dtype=np.float32) + 0.5
    x, y = np.meshgrid(x, y)
    pix_coords = np.stack([x, y], axis=-1).reshape(-1, 2)
    ip_coords = camera.cam_from_img(pix_coords)
    ip_coords = np.concatenate(
        [ip_coords, np.ones_like(ip_coords[:, :1])], axis=-1
    )
    ray_dirs = ip_coords / np.linalg.norm(ip_coords, axis=-1, keepdims=True)
    return torch.tensor(ray_dirs, dtype=torch.float32)


def _get_up(c2ws: torch.Tensor) -> torch.Tensor:
    right = c2ws[:, :3, 0]
    down = c2ws[:, :3, 1]
    forward = c2ws[:, :3, 2]
    A = torch.einsum("bi,bj->bij", right, right).sum(dim=0)
    A = A + torch.einsum("bi,bj->bij", forward, forward).sum(dim=0) * 0.02
    l, V = torch.linalg.eig(A)
    min_idx = torch.argmin(l.real)
    global_up = V[:, min_idx].real
    global_up = global_up * torch.einsum("bi,i->b", -down, global_up).sum().sign()
    return global_up


class COLMAPScene:
    """Load one COLMAP split (train/test) at a given downsample."""

    def __init__(self, datadir: str, split: str, downsample: int):
        import pycolmap

        assert downsample in [1, 2, 4, 8]
        self.root_dir = datadir
        self.colmap_dir = os.path.join(datadir, "sparse/0/")
        self.split = split
        self.downsample = downsample

        if downsample == 1:
            images_dir = os.path.join(datadir, "images")
        else:
            images_dir = os.path.join(datadir, f"images_{downsample}")
        if not os.path.exists(images_dir):
            raise ValueError(f"Images directory {images_dir} not found")

        reconstruction = pycolmap.Reconstruction()
        reconstruction.read(self.colmap_dir)
        if len(reconstruction.cameras) > 1:
            raise ValueError("Multiple cameras are not supported")

        names = sorted(im.name for im in reconstruction.images.values())
        indices = np.arange(len(names))
        if split == "train":
            names = list(np.array(names)[indices % 8 != 0])
        elif split == "test":
            names = list(np.array(names)[indices % 8 == 0])
        else:
            raise ValueError(f"Invalid split: {split}")
        names = [str(n) for n in names]

        im0 = Image.open(os.path.join(images_dir, names[0]))
        self.img_wh = im0.size  # (W, H)
        im0.close()

        camera = list(reconstruction.cameras.values())[0]
        camera.rescale(self.img_wh[0], self.img_wh[1])
        self.fx = camera.focal_length_x
        self.fy = camera.focal_length_y
        cam_ray_dirs = _get_cam_ray_dirs(camera)

        name_to_image = {im.name: im for im in reconstruction.images.values()}
        poses, all_rays, all_rgbs = [], [], []
        for name in tqdm(names, desc=f"colmap:{split}"):
            image = name_to_image[name]
            cfw = image.cam_from_world
            if callable(cfw):  # pycolmap >= 3.12 / 4.x: method
                cfw = cfw()
            c2w = torch.tensor(cfw.inverse().matrix(), dtype=torch.float32)
            poses.append(c2w)
            world_ray_dirs = torch.einsum("ij,kj->ik", cam_ray_dirs, c2w[:, :3])
            world_ray_origins = c2w[:, 3] + torch.zeros_like(cam_ray_dirs)
            world_rays = torch.cat(
                [world_ray_origins, world_ray_dirs], dim=-1
            ).reshape(self.img_wh[1], self.img_wh[0], 6)
            with Image.open(os.path.join(images_dir, image.name)) as im:
                rgbs = torch.tensor(
                    np.array(im.convert("RGB")), dtype=torch.float32
                ) / 255.0
            all_rays.append(world_rays)
            all_rgbs.append(rgbs)

        self.poses = torch.stack(poses)
        self.all_rays = torch.stack(all_rays)
        self.all_rgbs = torch.stack(all_rgbs)

        pts, cols = [], []
        for point in reconstruction.points3D.values():
            pts.append(point.xyz)
            cols.append(point.color)
        self.points3D = torch.tensor(np.array(pts), dtype=torch.float32)
        self.points3D_color = (
            torch.tensor(np.array(cols), dtype=torch.float32) / 255.0
        )


class DataHandler:
    """Train/test ray provider compatible with example/radfoam."""

    def __init__(
        self,
        dataset_args: Union[Namespace, dict],
        rays_per_batch: int,
        device: Union[str, torch.device] = "cuda",
    ):
        if isinstance(dataset_args, dict):
            dataset_args = Namespace(**dataset_args)
        self.args = dataset_args
        self.rays_per_batch = int(rays_per_batch)
        self.device = torch.device(device)
        self.img_wh = None

    def reload(self, split: str, downsample: Optional[int] = None) -> None:
        data_dir = os.path.join(self.args.data_path, self.args.scene)
        ds = downsample if downsample is not None else min(self.args.downsample)
        scene = COLMAPScene(data_dir, split=split, downsample=int(ds))

        self.img_wh = scene.img_wh
        self.fx = scene.fx
        self.fy = scene.fy
        self.c2ws = scene.poses.to(self.device)
        self.rays = scene.all_rays.to(self.device)
        self.rgbs = scene.all_rgbs.to(self.device)
        self.alphas = torch.ones_like(self.rgbs[..., :1])
        self.viewer_up = _get_up(self.c2ws.cpu()).to(self.device)
        self.viewer_pos = self.c2ws[0, :3, 3]
        self.viewer_forward = self.c2ws[0, :3, 2]
        self.points3D = scene.points3D.to(self.device)
        self.points3D_colors = scene.points3D_color.to(self.device)

        if split == "train":
            n, h, w, _ = self.rays.shape
            self.train_rays = self.rays.reshape(n * h * w, 6)
            self.train_rgbs = self.rgbs.reshape(n * h * w, 3)
            self.train_alphas = self.alphas.reshape(n * h * w, 1)
            self.batch_size = self.rays_per_batch

    def get_iter(
        self,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        n = self.train_rays.shape[0]
        bs = self.batch_size
        while True:
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, bs):
                idx = perm[s : s + bs]
                if idx.numel() < bs:
                    extra = perm[: bs - idx.numel()]
                    idx = torch.cat([idx, extra], dim=0)
                yield (
                    self.train_rays[idx],
                    self.train_rgbs[idx],
                    self.train_alphas[idx],
                )
