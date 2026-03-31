# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from copy import copy
import math
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from gaussian_renderer import render
from scene import Scene
from scene.cameras import AzureCamera, Camera, nrgbdCamera, syntheticCamera
from scene.gaussian_model import GaussianModel
from utils.image_utils import psnr, colorize
from utils.loss_utils import l1_loss


class GaussianTrainer(object):
    def __init__(self, data_root, model_cfg, pipe_cfg, optim_cfg):
        self.model_cfg = model_cfg
        self.pipe_cfg = pipe_cfg
        self.optim_cfg = optim_cfg

        data_info = data_root.split('/')
        self.seq_name = data_info[-1]
        self.category = data_info[-2]
        self.data_root = data_root.split(self.category)[0]

        self.data_type = model_cfg.data_type
        self.optical_flow = model_cfg.optical_flow

        self.pose_initialize_lr = optim_cfg.pose_initialize_lr
        self.pose_initialize_iter = optim_cfg.pose_initialize_iter
        self.pose_initialize_loss_convergence_threshold = optim_cfg.pose_initialize_loss_convergence_threshold
        self.depth_weight = optim_cfg.depth_weight

        self.rgb_images = OrderedDict()
        self.render_depth = OrderedDict()
        self.render_image = OrderedDict()
        self.gt_depth = OrderedDict()

        self.setup_dataset()

    def _setup_scene_dataset(self):
        source_path = self.model_cfg.source_path
        model_cfg = copy(self.model_cfg)
        model_cfg.model_path = ""
        gaussians = GaussianModel(3)
        scene = Scene(model_cfg, gaussians, shuffle=False)

        test_views = scene.getTestCameras().copy()
        train_views = scene.getTrainCameras().copy()
        all_views = train_views + test_views

        sample_rate = 2 if "Family" in source_path else 8
        ids = np.arange(len(all_views))
        self.i_test = ids[int(sample_rate / 2)::sample_rate]
        self.i_train = np.array([i for i in ids if i not in self.i_test])

        if "eval" in self.model_cfg.mode:
            viewpoint_stack = test_views
            print("Test images: ", len(viewpoint_stack))
        else:
            viewpoint_stack = train_views
            print("Train images: ", len(viewpoint_stack))

        image_names = [c.image_name for c in viewpoint_stack]
        print(image_names)

        self.data = viewpoint_stack
        self.seq_len = len(viewpoint_stack)

    def setup_dataset(self):
        self._setup_scene_dataset()

    def setup_model(self, pcd):
        radius = np.linalg.norm(pcd.points, axis=1).max()
        gaussians = GaussianModel(sh_degree=3)
        gaussians.create_from_pcd(pcd, math.ceil(radius))
        self.model = gaussians
        self.radius = radius

    def setup_optimizer(self, optim_cfg):
        pass

    def _prepare_scene_data_from_viewpoint(self, idx, camera_cls, orthogonal=True, pose=None, load_depth=True):
        viewpoint_camera = copy(self.data[idx])
        image_name = viewpoint_camera.image_name
        intrinsics = viewpoint_camera.intrinsics

        if getattr(viewpoint_camera, 'original_image', None) is not None:
            FoVx = viewpoint_camera.FoVx
            FoVy = viewpoint_camera.FoVy
            mask = viewpoint_camera.gt_alpha_mask
            image_torch = viewpoint_camera.original_image
        else:
            FoVx = viewpoint_camera.FovX
            FoVy = viewpoint_camera.FovY
            mask = None
            image_pil = Image.open(viewpoint_camera.image_path).convert("RGB")
            image_np = np.asarray(image_pil) / 255.0
            image_torch = torch.from_numpy(image_np).permute(2, 0, 1).float()

        if orthogonal:
            R = np.eye(3)
            t = np.zeros(3)
        elif pose is not None:
            R = pose[:3, :3]
            t = pose[:3, 3]
        else:
            R = np.eye(3)
            t = np.zeros(3)

        depth_tensor = None
        if load_depth and hasattr(viewpoint_camera, "depth") and viewpoint_camera.depth is not None:
            depth_tensor = viewpoint_camera.depth.cuda()
            self.gt_depth[idx] = depth_tensor

        if camera_cls in {AzureCamera, nrgbdCamera, syntheticCamera}:
            viewpoint_camera = camera_cls(
                idx,
                R,
                t,
                FoVx,
                FoVy,
                image_torch,
                gt_alpha_mask=mask,
                image_name=image_name,
                depth=depth_tensor,
                intrinsics=intrinsics,
                uid=idx,
                data_type=self.data_type,
                is_co3d=True,
            )
        else:
            viewpoint_camera = camera_cls(
                idx,
                R,
                t,
                FoVx,
                FoVy,
                image_torch,
                gt_alpha_mask=mask,
                image_name=image_name,
                intrinsics=intrinsics,
                uid=idx,
                data_type=self.data_type,
                is_co3d=True,
            )

        return viewpoint_camera

    def prepare_azure_data_from_viewpoint(self, idx, down_sample=True, orthogonal=True, pose=None, load_depth=True, **kwargs):
        return self._prepare_scene_data_from_viewpoint(
            idx,
            camera_cls=AzureCamera,
            orthogonal=orthogonal,
            pose=pose,
            load_depth=load_depth,
        )

    def prepare_synthetic_data_from_viewpoint(self, idx, down_sample=True, orthogonal=True, pose=None, load_depth=True, **kwargs):
        return self._prepare_scene_data_from_viewpoint(
            idx,
            camera_cls=syntheticCamera,
            orthogonal=orthogonal,
            pose=pose,
            load_depth=load_depth,
        )

    def prepare_nrgbd_data_from_viewpoint(self, idx, down_sample=True, orthogonal=True, pose=None, load_depth=True, **kwargs):
        return self._prepare_scene_data_from_viewpoint(
            idx,
            camera_cls=nrgbdCamera,
            orthogonal=orthogonal,
            pose=pose,
            load_depth=load_depth,
        )

    def prepare_data(self, idx, down_sample=True,
                     orthogonal=True, learn_pose=False,
                     pose=None, load_depth=True,
                     load_gt=False):
        if self.data_type == "azure":
            return self.prepare_azure_data_from_viewpoint(
                idx,
                down_sample=down_sample,
                orthogonal=orthogonal,
                pose=pose,
                load_depth=load_depth,
            )

        if self.data_type == "synthetic":
            return self.prepare_synthetic_data_from_viewpoint(
                idx,
                down_sample=down_sample,
                orthogonal=orthogonal,
                pose=pose,
                load_depth=load_depth,
            )

        if self.data_type == "nrgbd":
            return self.prepare_nrgbd_data_from_viewpoint(
                idx,
                down_sample=down_sample,
                orthogonal=orthogonal,
                pose=pose,
                load_depth=load_depth,
            )

        return self._prepare_scene_data_from_viewpoint(
            idx,
            camera_cls=Camera,
            orthogonal=orthogonal,
            pose=pose,
            load_depth=load_depth,
        )

    def _load_scene_viewpoint_cam(self, idx, camera_cls, pose=None, load_depth=False):
        viewpoint_camera = copy(self.data[idx])

        if getattr(viewpoint_camera, 'original_image', None) is not None:
            FoVx = viewpoint_camera.FoVx
            FoVy = viewpoint_camera.FoVy
            image_name = viewpoint_camera.image_name
            intrinsics = viewpoint_camera.intrinsics
            original_image = viewpoint_camera.original_image
            depth = viewpoint_camera.depth
        else:
            FoVx = viewpoint_camera.FovX
            FoVy = viewpoint_camera.FovY
            image_name = viewpoint_camera.image_name
            intrinsics = viewpoint_camera.intrinsics
            image_np = np.asarray(Image.open(viewpoint_camera.image_path).convert("RGB")) / 255.0
            original_image = torch.from_numpy(image_np).permute(2, 0, 1).float().cuda()
            depth = viewpoint_camera.depth

        if pose is None:
            R = np.eye(3)
            t = np.zeros(3)
        else:
            R = pose[:3, :3].numpy()
            t = pose[:3, 3].numpy()

        if camera_cls in {AzureCamera, nrgbdCamera, syntheticCamera}:
            viewpoint_camera = camera_cls(
                idx,
                R,
                t,
                FoVx,
                FoVy,
                original_image,
                gt_alpha_mask=None,
                image_name=image_name,
                depth=depth,
                intrinsics=intrinsics,
                uid=idx,
                data_type=self.data_type,
                is_co3d=True,
            )
            if hasattr(viewpoint_camera, "depth") and viewpoint_camera.depth is not None:
                depth_tensor = viewpoint_camera.depth.cuda()
                self.gt_depth[idx] = depth_tensor
        else:
            viewpoint_camera = camera_cls(
                idx,
                R,
                t,
                FoVx,
                FoVy,
                original_image,
                gt_alpha_mask=None,
                image_name=image_name,
                intrinsics=intrinsics,
                uid=idx,
                data_type=self.data_type,
                is_co3d=True,
            )

        return viewpoint_camera

    def load_viewpoint_cam(self, idx, pose=None, load_depth=False):
        if hasattr(self, "gs_render"):
            self.gs_render.gaussians.set_seq_idx(idx)

        if self.data_type == "azure":
            return self._load_scene_viewpoint_cam(
                idx,
                camera_cls=AzureCamera,
                pose=pose,
                load_depth=load_depth,
            )

        if self.data_type == "synthetic":
            return self._load_scene_viewpoint_cam(
                idx,
                camera_cls=syntheticCamera,
                pose=pose,
                load_depth=load_depth,
            )

        if self.data_type == "nrgbd":
            return self._load_scene_viewpoint_cam(
                idx,
                camera_cls=nrgbdCamera,
                pose=pose,
                load_depth=load_depth,
            )

        return self._load_scene_viewpoint_cam(
            idx,
            camera_cls=Camera,
            pose=pose,
            load_depth=load_depth,
        )

    def train_step(self, viewpoint_cam,
                   iteration, background,
                   pipe, optim_opt, colors_precomp=None):
        render_pkg = render(viewpoint_cam, self.model, pipe, background,
                            override_color=colors_precomp)
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"],
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["radii"],
        )

        gt_image = viewpoint_cam.original_image.cuda()
        loss = l1_loss(image, gt_image)
        loss.backward()

        with torch.no_grad():
            self.ema_loss_for_log = 0.4 * loss.item() + 0.6 * self.ema_loss_for_log
            psnr_train = psnr(image, gt_image).mean().double()

            if iteration < optim_opt.densify_until_iter:
                self.model.max_radii2D[visibility_filter] = torch.max(
                    self.model.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.model.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > optim_opt.densify_from_iter and iteration % optim_opt.densification_interval == 0:
                    size_threshold = 20 if iteration > optim_opt.opacity_reset_interval else None
                    self.model.densify_and_prune(
                        optim_opt.densify_grad_threshold,
                        0.005,
                        self.radius,
                        size_threshold,
                    )

                if iteration % optim_opt.opacity_reset_interval == 0:
                    self.model.reset_opacity()

            self.model.optimizer.step()
            self.model.optimizer.zero_grad(set_to_none=True)

        return loss, render_pkg, psnr_train

    def train(self, pipe, optim_opt, viewpoint_cam, colors_precomp=None):
        bg_color = [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        if colors_precomp is not None:
            background = torch.zeros_like(colors_precomp[0])

        progress_bar = tqdm(range(optim_opt.iterations), desc="Training progress")
        self.ema_loss_for_log = 0.0

        for iteration in range(1, optim_opt.iterations):
            self.model.update_learning_rate(iteration)

            if iteration % 1000 == 0:
                self.model.oneupSHdegree()

            loss, rend_dict, psnr_train = self.train_step(
                viewpoint_cam,
                iteration,
                background,
                pipe,
                optim_opt,
                colors_precomp=colors_precomp,
            )

            if iteration % 10 == 0:
                progress_bar.set_postfix({"PSNR": f"{psnr_train:.{2}f}"})
                progress_bar.update(10)

            if iteration == optim_opt.iterations:
                progress_bar.close()

    def obtain_center_feat(self):
        pass

    def visualize(self, render_pkg, filename):
        if "depth" in render_pkg:
            rend_depth = Image.fromarray(
                colorize(render_pkg["depth"].detach().cpu().numpy(), cmap='magma_r')
            ).convert("RGB")
            rend_depth.save(filename.replace(".png", "_depth.png"))

        if "acc" in render_pkg:
            rend_acc = Image.fromarray(
                colorize(render_pkg["acc"].detach().cpu().numpy(), cmap='magma_r')
            ).convert("RGB")
            rend_acc.save(filename.replace(".png", "_acc.png"))

        rend_img = Image.fromarray(
            np.asarray(
                render_pkg["render"].detach().cpu().permute(1, 2, 0).numpy() * 255.0,
                dtype=np.uint8,
            )
        ).convert("RGB")
        rend_img.save(filename)
