# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE_inria.md file.
#
# For inquiries contact  george.drettakis@inria.fr

import torch
from lietorch import SO3, SE3, Sim3, LieGroupParameter
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH, SH2RGB
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from utils.sh_utils import eval_sh, eval_sh_deblur
from scipy.spatial.transform import Rotation as R
import math

from unimatch.utils.utils import InputPadder

from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from utils.camera_conversion import matrix_to_quaternion

import torch.nn.functional as F
from trainer.flow_pose_finder import PoseFinder
from kornia.geometry.depth import depth_to_3d
import open3d as o3d
import copy

from scipy.spatial.transform import Rotation

class MAGaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree: int, view_dependent=True):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.rotate_xyz = False
        self.rotate_seq = False
        self.seq_idx = 0
        self.view_dependent = view_dependent
        self.accum_target_pcd = None
        self.initial_pose_list = []
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.P,
        )

    def restore(self, model_args, training_args):
        (self.active_sh_degree,
         self._xyz,
         self._features_dc,
         self._features_rest,
         self._scaling,
         self._rotation,
         self._opacity,
         self.max_radii2D,
         xyz_gradient_accum,
         denom,
         opt_dict,
         self.spatial_lr_scale,
         self.P) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        '''
         init_first_view()
         - self.rotate_xyz = False
         - self.rotate_seq = False
         
        '''
        if self.rotate_xyz:
            '''
            inv() because we save transformation that changes points from view N to view 0
            Here, we have to change points from 0 to N
            '''
            return self.P[self.seq_idx].inv().act(self._xyz) 
        else:
            return self._xyz
        
        xyz = self._xyz.clone()
        if self.rotate_xyz:
            xyz = self.P[0].retr().act(xyz)
            return xyz
        elif self.rotate_seq:
            xyz = self.P[self.seq_idx].retr().act(xyz)
            return xyz
        else:
            return self._xyz
        
    def get_xyz_deblur(self, pose):
        
        return pose.inv().act(self._xyz)
        

    def get_RT(self, idx=None):
        if getattr(self, "P", None) is None:
            return torch.eye(4, device="cuda")

        Rt = self.P[self.seq_idx].retr().matrix()
        return Rt.squeeze()

        if self.rotate_xyz:
            Rt = self.P[0].retr().matrix()
        else:
            if idx is None:
                Rt = self.P[self.seq_idx].retr().matrix()
            else:
                Rt = self.P[idx].retr().matrix()

        return Rt.squeeze()

    def set_seq_idx(self, idx):
        if idx < 0:
            self.rotate_seq = False
            self.rotate_xyz = False
        else:
            self.seq_idx = idx

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_features_noview(self):
        features_dc = self._features_dc.squeeze()
        return features_dc

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float, voxel_size: float = None):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        if self.view_dependent:
            fused_color = RGB2SH(torch.tensor(
                np.asarray(pcd.colors)).float().cuda())
        else:
            fused_color = torch.tensor(np.asarray(pcd.colors)).float().cuda()
        features = torch.zeros(
            (fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = fused_color[:, :3]
        features[:, 3:, 1:] = 0.0
        print("Number of points at initialization : ",
              fused_point_cloud.shape[0])

        scales = torch.ones_like(torch.from_numpy(np.asarray(pcd.points)).float().cuda()) * torch.log(torch.tensor(voxel_size * 0.5))
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(
            0.5 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(
            1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(
            features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device="cuda")

    def fix_position(self):
        self._xyz = nn.Parameter(self._xyz.detach().requires_grad_(False))
        self._features_dc = nn.Parameter(
            self._features_dc.detach().requires_grad_(False))
        self._features_rest = nn.Parameter(
            self._features_rest.detach().requires_grad_(False))

        self._scaling = nn.Parameter(
            self._scaling.detach().requires_grad_(False))
        self._rotation = nn.Parameter(
            self._rotation.detach().requires_grad_(False))
        self._opacity = nn.Parameter(
            self._opacity.detach().requires_grad_(False))
        _xyz = self._xyz.detach().clone()

    def freeze(self):
        self._xyz = nn.Parameter(self._xyz.detach().requires_grad_(False))
        self._features_dc = nn.Parameter(
            self._features_dc.detach().requires_grad_(False))
        self._features_rest = nn.Parameter(
            self._features_rest.detach().requires_grad_(False))
        self._scaling = nn.Parameter(
            self._scaling.detach().requires_grad_(False))
        self._rotation = nn.Parameter(
            self._rotation.detach().requires_grad_(False))
        self._opacity = nn.Parameter(
            self._opacity.detach().requires_grad_(False))


    def opacity_prune_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        l = []

        _xyz_lr = training_args.position_lr_init * self.spatial_lr_scale 
        feat_lr_factor = 1.0 

        l += [
            {'params': [self._xyz], 'lr': 0, "name": "xyz"},
            {'params': [self._features_dc], 'lr': 0, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': 0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr * feat_lr_factor, "name": "opacity"},
            {'params': [self._scaling], 'lr': 0, "name": "scaling"},
            {'params': [self._rotation], 'lr': 0, "name": "rotation"},
        ]
        for idx in range(len(self.P)):
            if idx == 0:
                continue
            l += [
                {'params': [self.P[idx]],
                    'lr': 0, "name": f"Pose_{idx}"},
            ]
            

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
    

    def ba_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")
    
        l = []

        _xyz_lr = training_args.position_lr_init * self.spatial_lr_scale 
        feat_lr_factor = 1.0 

        l += [
            {'params': [self._xyz], 'lr': _xyz_lr, "name": "xyz"},
            {'params': [self._features_dc], 'lr': 0, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': 0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr * feat_lr_factor, "name": "opacity"},
            {'params': [self._scaling], 'lr': 0, "name": "scaling"},
            {'params': [self._rotation], 'lr': 0, "name": "rotation"},
        ]
        for idx in range(len(self.P)):
            l += [
                {'params': [self.P[idx]],
                    'lr': training_args.camera_pose_lr, "name": f"Pose_{idx}"},
            ]
        

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def training_setup(self, training_args, fix_pos=False,
                       fix_feat=False, fit_pose=False):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        l = []

        _xyz_lr = training_args.position_lr_init * self.spatial_lr_scale if not fix_pos else 0.0
        feat_lr_factor = 1.0 if not fix_feat else 0.0

        l += [
            {'params': [self._xyz], 'lr': _xyz_lr, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr * feat_lr_factor, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0 * feat_lr_factor, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr * feat_lr_factor, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr * feat_lr_factor, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr * feat_lr_factor, "name": "rotation"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        if fit_pose:
            if self.rotate_seq:
                self.camera_optimizer = []
                for idx in range(len(self.P)):
                    l_cam = [
                        {'params': [self.P[idx]],'lr': training_args.camera_pose_lr, "name": "R"},
                    ]
                    self.camera_optimizer.append(torch.optim.Adam(l_cam, lr=0.0, eps=1e-15))
            else:
                l_cam = [
                    {'params': [self.P],'lr': training_args.camera_pose_lr, "name": "R"},
                ]
                self.camera_optimizer = [torch.optim.Adam(l_cam, lr=0.0, eps=1e-15)]

            self.camera_scheduler_args = get_expon_lr_func(lr_init=training_args.rotation_lr,
                                                           lr_final=training_args.rotation_lr * 0.1,
                                                           lr_delay_mult=0.1,
                                                           max_steps=training_args.position_lr_max_steps)
        else:
            self.camera_optimizer = None

    def training_setup_fix_position(self, training_args, gaussian_rot=True):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self.P[0]],'lr': training_args.camera_pose_lr, "name": "R"},
        ]
        if gaussian_rot:
            l += [
                {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
            ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def init_RT(self, pcd=None, pose=None):
        if pose is None:
            pose_init = torch.as_tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).cuda().requires_grad_(True)
            self.P = [LieGroupParameter(SE3(pose_init[None]))]
        else:
            quat = matrix_to_quaternion(pose[:3, :3])
            pose = torch.cat((pose[:3, 3], quat), - 1).cuda().requires_grad_(True)
            self.P = LieGroupParameter(SE3(pose[None]))

        self.rotate_xyz = True
        self.rotate_seq = False
    
    def draw_registration_result(self, source, target, transformation):
        source_temp = copy.deepcopy(source)
        target_temp = copy.deepcopy(target)
        source_temp.paint_uniform_color([1, 0.706, 0])
        target_temp.paint_uniform_color([0, 0.651, 0.929])
        source_temp.transform(transformation)
        o3d.visualization.draw_geometries([source_temp, target_temp])
        
    def draw_registration_result_three(self, source, target, additional):
        source_temp = copy.deepcopy(source)
        target_temp = copy.deepcopy(target)
        additional_temp = copy.deepcopy(additional)
        source_temp.paint_uniform_color([1, 0.706, 0])
        target_temp.paint_uniform_color([0, 0.651, 0.929])
        additional_temp.paint_uniform_color([1, 0, 0])
        o3d.visualization.draw_geometries([source_temp, target_temp, additional_temp])

    def initialize_virtual_poses(self):
        
        
        se3_list = []
        for i in range(len(self.P)):
            se3_list.append(self.P[i].log().detach())
        poses = torch.stack(se3_list)
        
        
        interp_poses = F.interpolate(poses.permute(2,0,1).unsqueeze(0), size=(len(self.P) * 3 - 2,1), mode="bicubic", align_corners=True)[0].permute(1,0,2).squeeze(-1)
        start_pose = 2 * interp_poses[0] - interp_poses[1]
        end_pose = 2 * interp_poses[-1] - interp_poses[-2]
        extended_virtual_poses = torch.cat((start_pose[None], interp_poses, end_pose[None]))
        
        self.SVP = nn.Parameter(torch.arange(0, len(extended_virtual_poses)-1, 3, dtype=torch.float, device='cuda').requires_grad_(True))
        
        self.EVP = nn.Parameter(torch.arange(2, len(extended_virtual_poses), 3, dtype=torch.float, device='cuda').requires_grad_(True))

        self.start_mid_end = extended_virtual_poses
        
        times = torch.linspace(0, len(extended_virtual_poses) - 1, len(extended_virtual_poses), device='cuda')
        se3_list = []
        for i in range(len(extended_virtual_poses)):
            se3_list.append(extended_virtual_poses[i].detach().cpu())
        poses = torch.stack(se3_list).to('cuda')        
        
        # If you have out of index error, reduce learning rate!!!
        # or it is too much camera motion to handle
        # Thanks to https://gist.github.com/chausies/c453d561310317e7eda598e229aea537
        def h_poly_helper(tt):
            A = torch.tensor([
                [1, 0, -3, 2],
                [0, 1, -2, 1],
                [0, 0, 3, -2],
                [0, 0, -1, 1]
                ], dtype=tt[-1].dtype, device='cuda')
            return [
                sum( A[i, j]*tt[j] for j in range(4) )
                for i in range(4) ]

        def h_poly(t):
            tt = [ None for _ in range(4) ]
            tt[0] = 1
            for i in range(1, 4):
                tt[i] = tt[i-1]*t
            return h_poly_helper(tt)

        def interp_func(x, y):
            "Returns integral of interpolating function"
            if y.shape[1]>1:
                m = (y[:,1:] - y[:,:-1])/(x[1:] - x[:-1])
                m = torch.cat([  m[:,0].reshape(-1,1), (m[:, 1:] + m[:, :-1])/2, m[:,-1].reshape(-1,1)  ], dim=1)
            def f(xs):
                if y.shape[1]==1: # in the case of 1 point, treat as constant function
                    return y[0] + torch.zeros_like(xs)
                ## set min max. Limitation of Cubic interpolation
                if xs > torch.max(x):
                    xs = torch.max(x)
                if xs < torch.min(x):
                    xs = torch.min(x)
                I = torch.searchsorted(x[1:], xs)
                dx = (x[I+1]-x[I])
                hh = h_poly((xs-x[I])/dx)
                return hh[0]*y[:,I] + hh[1]*m[:,I]*dx + hh[2]*y[:,I+1] + hh[3]*m[:,I+1]*dx
                
            return f
        
        def interp(xs):
            return interp_func(times,poses.T)(xs)
        
        self.camera_trajectory = interp

        
    def init_RT_optical_flow(self, optical_flow_model, viewpoint_cam_ref, viewpoint_cam_neigh,
                            pose_initialize_lr, pose_initialize_iter, depth_weight, 
                            pose_initialize_loss_convergence_threshold, accum=True, voxel_size=0.01):


        img_ref = viewpoint_cam_ref.original_image[None]
        img_neigh = viewpoint_cam_neigh.original_image[None]

        depth_ref = viewpoint_cam_ref.depth[None].to(device="cuda")
        depth_neigh = viewpoint_cam_neigh.depth[None].to(device="cuda")

        padder = InputPadder(img_ref.shape, padding_factor=32)
        img1_padded, img2_padded = padder.pad(img_ref, img_neigh)

        with torch.no_grad():
            results_dict = optical_flow_model(img1_padded, img2_padded, attn_type='swin', attn_splits_list=[2, 8], corr_radius_list=[-1, 4], prop_radius_list=[-1, 1], num_reg_refine=6, task='flow')

        flow_pr = results_dict['flow_preds'][-1]
        flow = padder.unpad(flow_pr[0])

        intrinsics = viewpoint_cam_ref.intrinsics
        intr_mat_tensor = torch.from_numpy(intrinsics).float().to(device="cuda")

        pose_finder = PoseFinder(img_ref, img_neigh, depth_ref, depth_neigh, flow, intr_mat_tensor, depth_weight, pose_initialize_loss_convergence_threshold)

        ## neigh pcd
        source_pts = depth_to_3d(depth_neigh[None], intr_mat_tensor[None], normalize_points=False)
        source_points = source_pts.squeeze().permute(1, 2, 0).detach().cpu().reshape(-1, 3).numpy()
        source_pcd = o3d.geometry.PointCloud()
        source_pcd.points = o3d.utility.Vector3dVector(source_points)

        
        target_pts = depth_to_3d(depth_ref[None], intr_mat_tensor[None], normalize_points=False)
        target_points = target_pts.squeeze().permute(1, 2, 0).detach().cpu().reshape(-1, 3).numpy()
        target_pcd = o3d.geometry.PointCloud()
        target_pcd.points = o3d.utility.Vector3dVector(target_points)

        ## rt: source -> target   
        rt = pose_finder.relative_pose[0].retr().matrix()[0].detach().cpu().numpy()
        source_pcd = source_pcd.transform(rt)
                    
        lr = pose_initialize_lr
        l = [{'params': [pose_finder.relative_pose[0]],'lr': lr, "name": "Relative pose"},]
        optimizer = torch.optim.Adam(l, lr=lr, eps=1e-15)
        
        prev_rt = rt
        prev_loss = 9999
        loss_cpu = 9999
        prev_status = -1
        loss_change = 9999
        status = -1
        final_icp_rt = np.identity(4)
        for i in range(pose_initialize_iter):
            
            optimizer.zero_grad()
            loss, status = pose_finder(loss_change)
            
            loss.backward()
            optimizer.step()

            source_pcd.transform(np.linalg.inv(prev_rt))
            rt = pose_finder.relative_pose[0].retr().matrix()[0].detach().cpu().numpy()
            source_pcd.transform(rt)

            prev_rt = rt
            loss_cpu = loss.data.detach().cpu() 

            if status != prev_status:
                prev_loss = 9999
                prev_status = status
            
            loss_change = np.abs(loss_cpu - prev_loss)
            prev_loss = loss_cpu

            if (status == 1) and (loss_change < pose_initialize_loss_convergence_threshold):
                source_pcd = source_pcd.voxel_down_sample(voxel_size=voxel_size*2)
                target_pcd = target_pcd.voxel_down_sample(voxel_size=voxel_size*2)
                source_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
                target_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))

                threshold = voxel_size * 2
                icp_iteration = 500
                prev_icp_rt = np.identity(4)

                rmse_prev = 9999
                
                if accum == False:

                    for i in range(icp_iteration):
                        reg_p2l = o3d.pipelines.registration.registration_icp(
                            source_pcd, target_pcd, threshold, np.identity(4),
                            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=1))
                        
                        icp_rt = reg_p2l.transformation
                        source_pcd.transform(icp_rt)
                        
                        prev_icp_rt = icp_rt
                        if np.abs(rmse_prev - reg_p2l.inlier_rmse) < 1e-8:
                            break
                        rmse_prev = reg_p2l.inlier_rmse
                        
                        
                        final_icp_rt = icp_rt @ final_icp_rt
                else:
                    print("accum == True")
                    if self.accum_target_pcd == None:
                        self.accum_target_pcd = target_pcd
                    
                    for i in range(icp_iteration):
                        
                        reg_p2l = o3d.pipelines.registration.registration_icp(
                            source_pcd, self.accum_target_pcd, threshold, np.identity(4),
                            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=1))
                        
                        icp_rt = reg_p2l.transformation
                        source_pcd.transform(icp_rt)

                        if np.abs(rmse_prev - reg_p2l.inlier_rmse) < 1e-8:
                            break
                        rmse_prev = reg_p2l.inlier_rmse
                        
                        
                        final_icp_rt = icp_rt @ final_icp_rt
                        
                    print(f'[{viewpoint_cam_ref.uid}] pcd size: {len(self.accum_target_pcd.points)}')
                    
                    
                    self.accum_target_pcd += source_pcd
                    self.accum_target_pcd = self.accum_target_pcd.voxel_down_sample(voxel_size=0.01)
                    self.accum_target_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
                
                break
            
        result = final_icp_rt @ rt
        quat = Rotation.from_matrix(result[:3, :3]).as_quat()
        trans = result[:3, 3]
        pose_data = np.concatenate((trans, quat), axis=-1).astype(np.float32)
        pose_init = torch.as_tensor(pose_data).cuda().requires_grad_(True)
        self.P = [LieGroupParameter(SE3(pose_init[None]))]
        
        self.rotate_xyz = True
        self.rotate_seq = False

        return


    def init_RT_seq(self, seq_len, pose=None):
        if pose is None:
            pose_init = torch.as_tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).cuda().requires_grad_(True)
            self.P = [LieGroupParameter(SE3(pose_init[None]))for _ in range(seq_len)]
        else:
            quat = R.from_matrix(pose[..., :3, :3].numpy()).as_quat()
            pose = torch.cat((pose[..., :3, 3], torch.from_numpy(quat).float()), -1).cuda().requires_grad_(True)
            self.P = [LieGroupParameter(SE3(pose[idx][None]))for idx in range(seq_len)]

        self.rotate_seq = True
        self.rotate_xyz = False

    def update_RT_seq(self, pose, idx):
        quat = matrix_to_quaternion(pose[:3, :3])
        quat = quat[..., [1, 2, 3, 0]]
        pose = torch.cat((pose[:3, 3], quat.float()), -
                         1).cuda().requires_grad_(True)
        self.P[idx] = LieGroupParameter(SE3(pose[None]))
        self.P[idx].group = SE3(pose[None])

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def update_learning_rate_camera(self, cam_idx, iteration):
        ''' Learning rate scheduling per step '''
        if isinstance(self.camera_optimizer, list):
            for param_group in self.camera_optimizer[cam_idx].param_groups:
                lr = self.camera_scheduler_args(iteration)
                param_group['lr'] = lr
        else:
            for param_group in self.camera_optimizer.param_groups:
                lr = self.camera_scheduler_args(iteration)
                param_group['lr'] = lr

    def freeze_camera(self):
        for param_group in self.camera_optimizer.param_groups:
            param_group['lr'] = 0.0

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(
            1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(
            1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4')
                      for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def export_gaussian(self, ):
        gassuian = {}
        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        max_radii2D = self.max_radii2D.detach().cpu().numpy()
        gassuian['xyz'] = xyz
        gassuian['normals'] = normals
        gassuian['f_dc'] = f_dc
        gassuian['f_rest'] = f_rest
        gassuian['opacities'] = opacities
        gassuian['scale'] = scale
        gassuian['rotation'] = rotation
        gassuian['max_radii2D'] = max_radii2D

        return gassuian

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.5))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path, num_gauss=-1):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])
        

        extra_f_names = [
            p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(
            extra_f_names, key=lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names) == 3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        features_extra = features_extra.reshape(
            (features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))


        scale_names = [
            p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [
            p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        if num_gauss == -1:
            num_gauss = xyz.shape[0]
        self._xyz = nn.Parameter(torch.tensor(
            xyz[:num_gauss], dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(
            features_dc[:num_gauss], dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(
            features_extra[:num_gauss], dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(
            opacities[:num_gauss], dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(
            scales[:num_gauss], dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(
            rots[:num_gauss], dtype=torch.float, device="cuda").requires_grad_(True))
        
        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device="cuda")

        
        R = torch.eye(3, device="cuda")
        T = torch.zeros(1, 3, device="cuda")
        self.R = nn.Parameter(R.requires_grad_(True))
        self.T = nn.Parameter(T.requires_grad_(True))
        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(
                    group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if group["name"] not in ["xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation"]:
                continue
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(
                    (group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            if group["name"] not in tensors_dict:
                continue
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation):
        d = {"xyz": new_xyz,
             "f_dc": new_features_dc,
             "f_rest": new_features_rest,
             "opacity": new_opacities,
             "scaling": new_scaling,
             "rotation": new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = torch.zeros(
            (self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask, torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)

        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, voxel_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)
        
        
        prune_mask_opacity = (self.get_opacity < min_opacity).squeeze()
        self.prune_points(prune_mask_opacity)
        
        prune_mask_scale = torch.mean(self.get_scaling, axis=1) < (voxel_size * 0.5 * 0.95) # 68% threshold
        self.prune_points(prune_mask_scale)
        
        
    def opacity_prune(self, max_grad, min_opacity, extent, max_screen_size):


        prune_mask = (self.get_opacity < min_opacity).squeeze()

        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def prune(self, max_grad, min_opacity, extent, max_screen_size):
        prune_mask = (self.get_opacity < min_opacity).squeeze()

        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(prune_mask, big_points_vs)

            prune_mask = torch.logical_or(torch.logical_or(
                prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def densify(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1


class MA3DGSRender:
    def __init__(self, sh_degree=3, white_background=False,
                 radius=1, view_dependent=False):

        self.sh_degree = sh_degree
        self.white_background = white_background
        self.radius = radius
        self.view_dependent = view_dependent

        self.gaussians = MAGaussianModel(sh_degree,
                                         view_dependent=self.view_dependent)

        self.bg_color = torch.tensor(
            [1, 1, 1] if white_background else [0, 0, 0],
            dtype=torch.float32,
            device="cuda",
        )

    def init_model(self, input=None, num_pts=10000, radius=1.0, voxel_size=None):

        if input is None:
            # init from random points
            phis = np.random.random((num_pts,)) * 2 * np.pi
            costheta = np.random.random((num_pts,)) * 2 - 1
            thetas = np.arccos(costheta)
            mu = np.random.random((num_pts,))
            radius = radius * np.cbrt(mu)
            x = radius * np.sin(thetas) * np.cos(phis)
            y = radius * np.sin(thetas) * np.sin(phis)
            z = radius * np.cos(thetas)
            xyz = np.stack((x, y, z), axis=1)

            shs = np.random.random((num_pts, 3)) / 255.0
            pcd = BasicPointCloud(
                points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3))
            )
            self.gaussians.create_from_pcd(pcd, 10)
            self.radius = radius.max()

        elif isinstance(input, BasicPointCloud):
            # load from a provided pcd
            radius = np.linalg.norm(input.points, axis=1).max()
            # TODO: check if this is correct with radius
            self.gaussians.create_from_pcd(input, radius, voxel_size=voxel_size)
            self.radius = radius
        else:
            # load from saved ply
            self.gaussians.load_ply(input)

    def reset_model(self):
        self.gaussians = MAGaussianModel(
            self.sh_degree, self.view_dependent)

    def render(
        self,
        viewpoint_camera,
        scaling_modifier=1.0,
        invert_bg_color=False,
        override_color=None,
        compute_cov3D_python=False,
        convert_SHs_python=False,
    ):
        """
        Render the scene. 

        Background tensor (bg_color) must be on GPU!
        """

        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = (
            torch.zeros_like(
                self.gaussians.get_xyz,
                dtype=self.gaussians.get_xyz.dtype,
                requires_grad=True,
                device="cuda",
            )
            + 0
        )
        try:
            screenspace_points.retain_grad()
        except:
            pass

        # Set up rasterization configuration
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

        '''
        viewpoint_camera = Camera(idx, R, t, FoVx, FoVy, image_torch,
                                  gt_alpha_mask=mask, image_name=image_name,
                                  intrinsics=intrinsics,
                                  uid=idx, is_co3d=True)
        '''

        raster_settings = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=self.bg_color if not invert_bg_color else 1 - self.bg_color,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=self.gaussians.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=False,
        )
        

        rasterizer = GaussianRasterizer(raster_settings=raster_settings)

        means3D = self.gaussians.get_xyz
        means2D = screenspace_points
        opacity = self.gaussians.get_opacity

        # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
        # scaling / rotation by the rasterizer.
        scales = None
        rotations = None
        cov3D_precomp = None
        if compute_cov3D_python:
            cov3D_precomp = self.gaussians.get_covariance(scaling_modifier)
        else:
            scales = self.gaussians.get_scaling
            rotations = self.gaussians.get_rotation

        # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
        # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
        shs = None
        colors_precomp = None
        if colors_precomp is None:
            if convert_SHs_python:
                if self.view_dependent:
                    shs_view = self.gaussians.get_features.transpose(1, 2).view(-1, 3, (self.gaussians.max_sh_degree + 1) ** 2)
                    fidx = viewpoint_camera.uid
                    camera_center = self.gaussians.get_RT(fidx).inverse()[:3, 3].detach()
                    camera_center = camera_center[None].repeat(self.gaussians.get_features.shape[0], 1)
                    dir_pp = self.gaussians._xyz - camera_center
                    dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
                    sh2rgb = eval_sh(self.gaussians.active_sh_degree, shs_view, dir_pp_normalized)
                    colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
                else:
                    colors_precomp = self.gaussians.get_features_noview
            else:
                shs = self.gaussians.get_features
        else:
            colors_precomp = override_color


        # Rasterize visible Gaussians to image, obtain their radii (on screen).
        out = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp,
        )
        if len(out) == 4:
            rendered_image, radii, rendered_depth, rendered_alpha = out
            rendered_image = rendered_image.clamp(0, 1)

            # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
            # They will be excluded from value updates used in the splitting criteria.
            return {
                "image": rendered_image,
                "depth": rendered_depth,
                "alpha": rendered_alpha,
                "viewspace_points": screenspace_points,
                "visibility_filter": radii > 0,
                "radii": radii,
            }
        elif len(out) == 3:
            rendered_image, radii, rendered_depth = out

            rendered_image = rendered_image.clamp(0, 1)

            # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
            # They will be excluded from value updates used in the splitting criteria.
            return {
                "image": rendered_image,
                "depth": rendered_depth,
                "viewspace_points": screenspace_points,
                "visibility_filter": radii > 0,
                "radii": radii,
            }
            
    def render_deblur(
        self,
        viewpoint_camera,
        virtual_pose,
        scaling_modifier=1.0,
        invert_bg_color=False,
        override_color=None,
        compute_cov3D_python=False,
        convert_SHs_python=False,
    ):
        """
        Render the scene. 

        Background tensor (bg_color) must be on GPU!
        """

        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = (
            torch.zeros_like(
                self.gaussians.get_xyz,
                dtype=self.gaussians.get_xyz.dtype,
                requires_grad=True,
                device="cuda",
            )
            + 0
        )
        try:
            screenspace_points.retain_grad()
        except:
            pass

        # Set up rasterization configuration
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)


        raster_settings = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=self.bg_color if not invert_bg_color else 1 - self.bg_color,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=self.gaussians.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=False,
        )
        

        rasterizer = GaussianRasterizer(raster_settings=raster_settings)

        means3D = self.gaussians.get_xyz_deblur(virtual_pose)
        means2D = screenspace_points
        opacity = self.gaussians.get_opacity

        # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
        # scaling / rotation by the rasterizer.
        scales = None
        rotations = None
        cov3D_precomp = None
        if compute_cov3D_python:
            cov3D_precomp = self.gaussians.get_covariance(scaling_modifier)
        else:
            scales = self.gaussians.get_scaling
            rotations = self.gaussians.get_rotation

        # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
        # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
        
        
        shs = None
        colors_precomp = None
        if colors_precomp is None:
            if convert_SHs_python:
                if self.view_dependent:
                    
                    fidx = viewpoint_camera.uid
                    camera_center = self.gaussians.get_RT(fidx).inverse()[:3, 3].detach()
                    camera_center = camera_center[None,...]
                    dir_pp = self.gaussians._xyz.detach() - camera_center
                    dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
                    sh2rgb = eval_sh_deblur(self.gaussians.active_sh_degree, 
                                     self.gaussians._features_dc.view(self.gaussians._features_dc.shape[0],3,1), 
                                     self.gaussians._features_rest.view(self.gaussians._features_dc.shape[0],3,-1), 
                                     dir_pp_normalized)
                    colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
                    
                    
                else:
                    colors_precomp = self.gaussians.get_features_noview
            else:
                shs = self.gaussians.get_features
        else:
            colors_precomp = override_color


        # Rasterize visible Gaussians to image, obtain their radii (on screen).
        out = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp,
        )
        if len(out) == 4:
            rendered_image, radii, rendered_depth, rendered_alpha = out
            rendered_image = rendered_image.clamp(0, 1)

            # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
            # They will be excluded from value updates used in the splitting criteria.
            return {
                "image": rendered_image,
                "depth": rendered_depth,
                "alpha": rendered_alpha,
                "viewspace_points": screenspace_points,
                "visibility_filter": radii > 0,
                "radii": radii,
            }
        elif len(out) == 3:
            rendered_image, radii, rendered_depth = out

            rendered_image = rendered_image.clamp(0, 1)

            # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
            # They will be excluded from value updates used in the splitting criteria.
            return {
                "image": rendered_image,
                "depth": rendered_depth,
                "viewspace_points": screenspace_points,
                "visibility_filter": radii > 0,
                "radii": radii,
            }
            
            
