# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os
os.umask(0)
from random import randint
import copy
import json
import pdb

import cv2
import numpy as np
import open3d as o3d
import torch
from kornia.geometry.depth import depth_to_3d
from plyfile import PlyData, PlyElement
from tqdm import tqdm

from scene.gaussian_model_ma3dgs import MA3DGSRender as GS_Render
from unimatch.unimatch import UniMatch
from utils.graphics_utils import BasicPointCloud
from utils.sh_utils import SH2RGB

from .losses import Loss
from .trainer import GaussianTrainer


class MAGaussianTrainer(GaussianTrainer):
    '''     
     - model_cfg
    ['data_device', 'data_type', 'eval', 'images', 'mode', 'model_path', 'resolution', 'rot_type', 'sh_degree', 'source_path', 'traj_opt', 'view_dependent', 'white_background']
    
     - pipe_cfg
    ['compute_cov3D_python', 'convert_SHs_python', 'debug', 'distortion', 'expname', 'init_mode', 'interval', 'refine', 'use_gt_pcd', 'use_mask', 'use_mono', 'use_ref_img', 'use_sampon']

     - optim_cfg
    ['densification_interval', 'densify_from_iter', 'densify_grad_threshold', 'densify_interval', 'densify_until_iter', 'depth_loss_type', 'feature_lr', 'iterations', 'lambda_depth', 'lambda_dist_2nd_loss', 'lambda_dssim', 'lambda_pc', 'lambda_rgb_s', 'match_method', ...]
    '''
    def __init__(self, data_root, model_cfg, pipe_cfg, optim_cfg):
        super().__init__(data_root, model_cfg, pipe_cfg, optim_cfg)
        self.model_cfg = model_cfg
        self.pipe_cfg = pipe_cfg
        self.optim_cfg = optim_cfg

        self.gs_render = GS_Render(white_background=False,
                                   view_dependent=model_cfg.view_dependent,)
        self.gs_render_local = GS_Render(white_background=False,
                                         view_dependent=model_cfg.view_dependent,)
        self.use_mask = self.pipe_cfg.use_mask
        self.use_mono = self.pipe_cfg.use_mono
        self.near = 0.01
        self.setup_losses()

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model = UniMatch(feature_channels=128,
                        num_scales=2,
                        upsample_factor=4,
                        num_head=1,
                        ffn_dim_expansion=4,
                        num_transformer_layers=6,
                        reg_refine=True,
                        task='flow').to(device)
        loc = 'cuda:{}'.format(0) if torch.cuda.is_available() else 'cpu'
        checkpoint = torch.load("unimatch/pretrained/gmflow-scale2-regrefine6-mixdata-train320x576-4e7b215d.pth", map_location=loc)
        model.load_state_dict(checkpoint['model'], strict=False)
        model.eval()

        self.optical_flow_model = model

    def setup_losses(self):
        self.loss_func = Loss(self.optim_cfg)
        

    def ba_train_step(self,
                   gs_render,
                   viewpoint_cam,
                   voxel_size, 
                   iteration,
                   pipe,
                   optim_opt,
                   colors_precomp=None,
                   update_gaussians=True,
                   update_cam=True,
                   update_distort=False,
                   prev_gaussians=None,
                   use_reproject=False,
                   use_matcher=False,
                   ref_fidx=None,
                   reset=True,
                   densify=False,
                   reproj_loss=None,
                   **kwargs,
                   ):
        
        '''
         - gs_render
        ['bg_color', 'gaussians', 'init_model', 'radius', 'render', 'reset_model', 'sh_degree', 'view_dependent', 'white_background']

         - gs_render.gaussians
        ['P', 'active_sh_degree', 'add_densification_stats', 'capture', 'cat_tensors_to_optimizer', 'construct_list_of_attributes', 'covariance_activation', 'create_from_pcd', 'denom', 'densification_postfix', 'densify', 'densify_and_clone', 'densify_and_prune', 'densify_and_split', ...]

        
         - render_pkg
        ['clear', 'copy', 'fromkeys', 'get', 'items', 'keys', 'pop', 'popitem', 'setdefault', 'update', 'values']
        '''
        
        render_pkg = gs_render.render(
            viewpoint_cam,
            compute_cov3D_python=pipe.compute_cov3D_python,
            convert_SHs_python=pipe.convert_SHs_python,
            override_color=colors_precomp)

        _, viewspace_point_tensor, visibility_filter, radii = (render_pkg["image"],
                                    render_pkg["viewspace_points"],
                                    render_pkg["visibility_filter"],
                                    render_pkg["radii"])

        loss = self.compute_loss(render_pkg, viewpoint_cam, pipe, iteration, use_reproject, use_matcher, ref_fidx, **kwargs)
        beta_loss = torch.mean(torch.square(gs_render.gaussians.get_opacity) * torch.square(1 - gs_render.gaussians.get_opacity))
        
        total_loss = loss + 1 * beta_loss
        total_loss.backward()
        
        with torch.no_grad():
            if densify:
                # Keep track of max radii in image-space for pruning
                try:
                    gs_render.gaussians.max_radii2D[visibility_filter] = torch.max(gs_render.gaussians.max_radii2D[visibility_filter],
                                                                                   radii[visibility_filter])
                except:
                    pdb.set_trace()
                gs_render.gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration % optim_opt.densification_interval == 0:
                    size_threshold = 20 if iteration > optim_opt.opacity_reset_interval else None
                    self.gs_render.gaussians.densify_and_prune(optim_opt.densify_grad_threshold, 0.8, gs_render.radius, size_threshold, voxel_size)

                if iteration % optim_opt.opacity_reset_interval == 0 and iteration < optim_opt.reset_until_iter:
                    gs_render.gaussians.reset_opacity()


            if update_gaussians:
                '''
                gs_render.gaussians.get_RT()
                '''
                gs_render.gaussians.optimizer.step()
                gs_render.gaussians.optimizer.zero_grad(set_to_none=True)
                

        return loss.item()
    
    
    def save_ply(self, path):
        xyz = self.gs_render.gaussians._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self.gs_render.gaussians._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self.gs_render.gaussians._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self.gs_render.gaussians._opacity.detach().cpu().numpy()
        scale = self.gs_render.gaussians._scaling.detach().cpu().numpy()
        rotation = self.gs_render.gaussians._rotation.detach().cpu().numpy()
        
        dtype_full = [(attribute, 'f4') for attribute in self.gs_render.gaussians.construct_list_of_attributes()]
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def _save_initial_points_ply(self, points_list, colors_list, output_path):
        xyz_ = np.vstack(points_list)
        rgb_ = np.vstack(colors_list)

        out_pcd = o3d.geometry.PointCloud()
        out_pcd.points = o3d.utility.Vector3dVector(xyz_)
        out_pcd.colors = o3d.utility.Vector3dVector(rgb_)
        out_pcd = out_pcd.voxel_down_sample(voxel_size=self.optim_cfg.voxel_size)

        xyz = np.asarray(out_pcd.points)
        rgb = np.asarray(out_pcd.colors)

        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                 ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
                 ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        normals = np.zeros_like(xyz)

        elements = np.empty(xyz.shape[0], dtype=dtype)
        attributes = np.concatenate((xyz, normals, rgb), axis=1)
        elements[:] = list(map(tuple, attributes))

        vertex_element = PlyElement.describe(elements, 'vertex')
        ply_data = PlyData([vertex_element])
        ply_data.write(output_path)

    def _save_reduced_initial_ply(self, point_cloud, output_path):
        xyz = np.asarray(point_cloud.points)
        rgb = np.asarray(point_cloud.colors) * 255

        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                 ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
                 ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        normals = np.zeros_like(xyz)

        elements = np.empty(xyz.shape[0], dtype=dtype)
        attributes = np.concatenate((xyz, normals, rgb), axis=1)
        elements[:] = list(map(tuple, attributes))

        vertex_element = PlyElement.describe(elements, 'vertex')
        ply_data = PlyData([vertex_element])
        ply_data.write(output_path)
    
    def bundle_adjustment(self):
        self.loss_func.depth_loss_type = "l1"
        
        # Initialize gaussians with the base optimization config.
        self.gs_render.gaussians.ba_setup(self.optim_cfg)

        # Use BA-specific copies so global configs remain unchanged.
        ba_optim_cfg = copy.copy(self.optim_cfg)
        ba_pipe_cfg = copy.copy(self.pipe_cfg)
        ba_optim_cfg.densify_from_iter = self.optim_cfg.ba_densify_from_iter
        ba_optim_cfg.densification_interval = self.seq_len * self.optim_cfg.ba_densification_interval
        ba_optim_cfg.opacity_reset_interval = self.seq_len * self.optim_cfg.ba_opacity_reset_interval
        if self.optim_cfg.ba_reset_until_iter < 0:
            ba_optim_cfg.reset_until_iter = self.seq_len * self.optim_cfg.ba_reset_until_iter_factor
        else:
            ba_optim_cfg.reset_until_iter = self.optim_cfg.ba_reset_until_iter

        num_iterations = self.seq_len * self.optim_cfg.ba_iterations
        progress_bar = tqdm(range(num_iterations), desc="Training progress")
        
        os.makedirs(f"{self.model_cfg.source_path}/ba_renders", exist_ok=True)
        
        for iteration in range(1, num_iterations+1):
            fidx = randint(0, self.seq_len-1)
            self.global_iteration += 1
            viewpoint_cam = self.load_viewpoint_cam(fidx, load_depth=True)
            self.gs_render.gaussians.update_learning_rate(self.global_iteration)
            loss = self.ba_train_step(self.gs_render,
                                    viewpoint_cam, self.optim_cfg.voxel_size, 
                                    self.global_iteration,
                                    ba_pipe_cfg, ba_optim_cfg,
                                    depth_gt=self.gt_depth[fidx],
                                    update_gaussians=True,
                                    update_cam=False,
                                    densify=True
                                    )
            
            torch.cuda.empty_cache()
            if self.global_iteration % 10 == 0:
                progress_bar.update(10)
            
            if self.global_iteration % 100 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{loss:.07f}", "Number points": f"{self.gs_render.gaussians.get_xyz.shape[0]}", 
                    "Opacity": f"{100 * torch.sum((self.gs_render.gaussians.get_opacity > 0.9) * 1.0) / self.gs_render.gaussians._xyz.shape[0]:.02f}%", 
                    "Scale": f"{100 * torch.sum((torch.mean(self.gs_render.gaussians.get_scaling, axis=1) < self.optim_cfg.voxel_size * 0.5 * 1.05) * (torch.mean(self.gs_render.gaussians.get_scaling,axis=1) > self.optim_cfg.voxel_size * 0.5 * 0.95) * 1.0) / self.gs_render.gaussians._xyz.shape[0]:.02f}%"})

                viewpoint_cam = self.load_viewpoint_cam(fidx,)
                render_dict = self.gs_render.render(viewpoint_cam,compute_cov3D_python=ba_pipe_cfg.compute_cov3D_python,convert_SHs_python=ba_pipe_cfg.convert_SHs_python)
                cv2.imwrite(f"{self.model_cfg.source_path}/ba_renders/rendered_depth_{fidx}_{self.global_iteration}.exr", render_dict["depth"][0].detach().cpu().numpy())
                del render_dict
            
            if iteration == num_iterations:        
                rendered_depth_path = f"{self.model_cfg.source_path}/rendered_depth"
                os.makedirs(rendered_depth_path, exist_ok=True)
                for i in range(len(self.gs_render.gaussians.P)):
                    viewpoint_cam = self.load_viewpoint_cam(i,)
                    virtual_pose = self.gs_render.gaussians.P[i]
                    render_dict = self.gs_render.render_deblur(viewpoint_cam, virtual_pose,compute_cov3D_python=ba_pipe_cfg.compute_cov3D_python,convert_SHs_python=ba_pipe_cfg.convert_SHs_python)
                    cv2.imwrite(f"{self.model_cfg.source_path}/rendered_depth/depth_{i}.exr", render_dict["depth"][0].detach().cpu().numpy())                
                    del render_dict

                progress_bar.close()
            torch.cuda.empty_cache()
            
        
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
                ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        xyz = self.gs_render.gaussians._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        shs_view = self.gs_render.gaussians.get_features.transpose(1, 2).view(-1, 3, (self.gs_render.gaussians.max_sh_degree + 1) ** 2)
        rgb = SH2RGB(shs_view)[:,:,0].detach().cpu().numpy() * 255
        elements = np.empty(xyz.shape[0], dtype=dtype)
        attributes = np.concatenate((xyz, normals, rgb), axis=1)
        elements[:] = list(map(tuple, attributes))
        
        vertex_element = PlyElement.describe(elements, 'vertex')
        ply_data = PlyData([vertex_element])
        ply_data.write(f"{self.model_cfg.source_path}/ba_point_cloud.ply")
        ba_pose_path = f"{self.model_cfg.source_path}/ba_poses.npy"
        ba_pose_list = []
        for i in range(len(self.gs_render.gaussians.P)):
            rt =self.gs_render.gaussians.P[i].retr().matrix()[0].detach().cpu().numpy()
            ba_pose_list.append(rt)
        
        np.save(ba_pose_path, np.array(ba_pose_list))
        
        self.save_ply(f"{self.model_cfg.source_path}/ba_continue.ply")
                
        torch.cuda.empty_cache()
        return
    
    
    def calculate_pose_only(self, view_idx, view_idx_prev):

        viewpoint_cam = self.prepare_data(view_idx, orthogonal=True,down_sample=True)
        img = viewpoint_cam.original_image[None]
        depth = viewpoint_cam.depth[None].to(device="cuda")
        intrinsics = viewpoint_cam.intrinsics
        intr_mat_tensor = torch.from_numpy(intrinsics).float().to(device="cuda")
        
        
        pts = depth_to_3d(depth[None], intr_mat_tensor[None], normalize_points=False)
        pts_reshaped = pts.squeeze().permute(1, 2, 0).reshape(-1, 3).detach().cpu().numpy()
        img_reshaped = (img[0].permute(1,2,0).reshape(-1,3).detach().cpu().numpy() * 255).astype(np.uint8)
        
        if view_idx == 0:
            rt = np.eye(4,dtype=np.float32)
            self.gs_render_local.gaussians.initial_pose_list.append(rt)
            return pts_reshaped, img_reshaped, [rt]

        viewpoint_cam_prev = self.load_viewpoint_cam(view_idx_prev, load_depth=True)
        
        self.gs_render_local.gaussians.init_RT_optical_flow(self.optical_flow_model, viewpoint_cam, viewpoint_cam_prev, \
                                                self.pose_initialize_lr, self.pose_initialize_iter, self.depth_weight, \
                                                self.pose_initialize_loss_convergence_threshold, accum=False, voxel_size=self.optim_cfg.voxel_size)


        rt =self.gs_render_local.gaussians.P[0].inv().matrix().detach().cpu().numpy()

        p = self.gs_render_local.gaussians.initial_pose_list[-1] @ rt[0]
        self.gs_render_local.gaussians.initial_pose_list.append(p)
        
        return pts_reshaped, img_reshaped
            
    
    @staticmethod
    def _calculate_translation_error(gt_poses, pred_poses):
        gt_translation = gt_poses[:, 0:3, 3]
        pred_translation = pred_poses[:, 0:3, 3]
        translation_errors = np.linalg.norm(gt_translation - pred_translation, axis=1)
        return np.mean(translation_errors), translation_errors

    @staticmethod
    def _calculate_rotation_error(gt_poses, pred_poses):
        rotation_errors = []
        for i in range(len(gt_poses)):
            gt_rotation = gt_poses[i, 0:3, 0:3]
            pred_rotation = pred_poses[i, 0:3, 0:3]
            relative_rotation = np.linalg.inv(pred_rotation) @ gt_rotation
            trace = np.trace(relative_rotation)
            rotation_angle = np.abs(np.arccos(np.clip((trace - 1) / 2.0, -1.0, 1.0)))
            rotation_errors.append(np.degrees(rotation_angle))
        return np.mean(rotation_errors), rotation_errors

    def train_from_progressive(self, ):
        '''
         - pipe_cfg
        ['compute_cov3D_python', 'convert_SHs_python', 'debug', 'distortion', 'expname', 'init_mode', 'interval', 'refine', 'use_gt_pcd', 'use_mask', 'use_mono', 'use_ref_img', 'use_sampon']

        - optim_cfg
        ['densification_interval', 'densify_from_iter', 'densify_grad_threshold', 'densify_interval', 'densify_until_iter', 'depth_loss_type', 'feature_lr', 'iterations', 'lambda_depth', 'lambda_dist_2nd_loss', 'lambda_dssim', 'lambda_pc', 'lambda_rgb_s', 'match_method', ...] 

         - result_path
        'output/progressive/Tanks_Francis'

         - self.data
            train_view     if model_cfg.mode == train
            test_view      if model_cfg.mode == eval
        '''
        single_step = 500

        if self.seq_len > 10:
            num_iterations = single_step * (self.seq_len // 10) * 10
        else:
            num_iterations = single_step

        # Used by gaussians.ba_setup(self.optim_cfg) for LR scheduler length.
        self.optim_cfg.position_lr_max_steps = num_iterations

        max_frame = self.seq_len
        start_frame = 1
        end_frame = max_frame

        '''
        Estimate initial pose and point cloud
        gs_render_local
        '''
        
        initial_pose_path = f"{self.model_cfg.source_path}/initial_poses.npy"
        initial_points_path = f"{self.model_cfg.source_path}/initial_points.ply"
        if (not os.path.isfile(initial_pose_path)) and (not os.path.isfile(initial_points_path)):
            
            pts_list = []
            color_list = []
            for fidx in range(start_frame-1, end_frame):
                print(f"fitting frame {fidx} to {fidx-1}")                               
                result = self.calculate_pose_only(fidx, fidx-1)            
                mask = np.linalg.norm(result[0], axis=1)>0
                masked_pts = result[0][mask]                
                pts = ((self.gs_render_local.gaussians.initial_pose_list[fidx] @ np.concatenate((masked_pts, np.ones((masked_pts.shape[0],1))), axis=1).T).T)[:,:-1]                           
                pts_list.append(pts)
                color_list.append(result[1][mask])
                
            np.save(initial_pose_path, self.gs_render_local.gaussians.initial_pose_list)
            self._save_initial_points_ply(pts_list, color_list, initial_points_path)
                
        initial_pcd = o3d.io.read_point_cloud(initial_points_path)
        initial_poses = np.load(initial_pose_path)
        
        
        '''
        Bundle adjustment => refine pose and point cloud
        gs_render
        '''

        self.global_iteration = 0
        self.gs_render.reset_model()
        
        ba_pcd_path = f"{self.model_cfg.source_path}/ba_continue.ply"
        ba_pose_path = f"{self.model_cfg.source_path}/ba_poses.npy"
        
        if (not os.path.isfile(ba_pcd_path)) and (not os.path.isfile(ba_pose_path)):
            
            print(f"Number of points: {np.array(initial_pcd.points).shape[0]}")
            initial_pcd = initial_pcd.voxel_down_sample(voxel_size=self.optim_cfg.voxel_size)
            print(f"Reduced number of points: {np.array(initial_pcd.points).shape[0]}")

            self._save_reduced_initial_ply(
                initial_pcd,
                f"{self.model_cfg.source_path}/reduced_initial.ply",
            )
            pcd = BasicPointCloud(np.asarray(initial_pcd.points), np.asarray(initial_pcd.colors), np.asarray(initial_pcd.normals))
            
            self.gs_render.init_model(pcd, voxel_size=self.optim_cfg.voxel_size)
            self.gs_render.gaussians.init_RT_seq(self.seq_len, pose=torch.tensor(initial_poses))
            self.gs_render.gaussians.rotate_xyz = True    
            self.bundle_adjustment()
        
        torch.cuda.empty_cache()
        for i in range(len(self.data)):
            rendered_depth = torch.from_numpy(cv2.imread(f"{self.model_cfg.source_path}/rendered_depth/depth_{i}.exr", -1))
            self.data[i].depth = rendered_depth
        
        return
        
    def compute_loss(self,
                     render_dict,
                     viewpoint_cam,
                     pipe_opt,
                     iteration,
                     use_reproject=False,
                     use_matcher=False,
                     ref_fidx=None,
                     **kwargs):
        loss = 0.0
        if "image" in render_dict:
            image = render_dict["image"]
            gt_image = viewpoint_cam.original_image.cuda()
        if "depth" in render_dict:
            depth = render_dict["depth"]
            depth[depth < self.near] = self.near
            kwargs['depth_pred'] = depth

        alpha = render_dict['alpha']

        loss = self.loss_func(image, gt_image, alpha, **kwargs)
        return loss

