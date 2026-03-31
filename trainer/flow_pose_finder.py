# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import torch
import torch.nn as nn
from lietorch import SO3, SE3, Sim3, LieGroupParameter
from kornia.geometry.depth import depth_to_3d, depth_to_3d_v2, depth_to_normals
from kornia.geometry.camera.perspective import project_points
import torch.nn.functional as F


class PoseFinder(nn.Module):
    def __init__(self, img_ref, img_neigh, depth_ref, depth_neigh, flow, intr_mat_tensor, depth_weight, threshold):
        super().__init__()
        pose_init = torch.as_tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).cuda().requires_grad_(True)
        self.relative_pose = [LieGroupParameter(SE3(pose_init[None]))]

        self.img_ref = img_ref
        self.img_neigh = img_neigh
        self.depth_ref = depth_ref
        self.depth_neigh = depth_neigh
        self.flow = flow
        self.intr_mat_tensor = intr_mat_tensor
        self.depth_weight = depth_weight
        self.status = 0
        self.threshold = threshold
        
        
    def forward(self, loss_change):
        pts = depth_to_3d(self.depth_ref[None], self.intr_mat_tensor[None], normalize_points=False)
        pts_reshaped = pts.squeeze().permute(1, 2, 0).reshape(-1, 3)
        transformed_pts = self.relative_pose[0].inv().act(pts_reshaped)        
        projected_pts = project_points(transformed_pts, self.intr_mat_tensor)

        _, h, w = self.depth_ref.shape
        flow = self.flow.permute(1,2,0).reshape(-1,2)
        
        y_ = torch.linspace(0, h-1, steps=h).to(device="cuda")
        x_ = torch.linspace(0, w-1, steps=w).to(device="cuda")
        y, x = torch.meshgrid((y_, x_))
        coords = torch.stack((x,y), dim=2).reshape(-1,2)

        mask_ = self.depth_ref > 0
        mask_ref = mask_.squeeze().reshape(-1)

        depth_flow = projected_pts - coords
        pix_diff = depth_flow - flow
    
        R = self.relative_pose[0].retr().matrix()[0][0:3,0:3]
        T = self.relative_pose[0].retr().matrix()[0][0:3,3]
        
        cam_center_1_2 = - R.T @ T
        cam_center_2_1 = T

        p1_sin = torch.abs(torch.norm(pts_reshaped, dim=1)) * \
            torch.sin(
                torch.arccos(
                    torch.div(
                        torch.einsum('ij,j->i', pts_reshaped,cam_center_2_1), 
                        (torch.norm(cam_center_2_1) * torch.norm(pts_reshaped, dim=1)) + 1e-6)))
        

        p_pts_y_ = 2 * projected_pts[:,1] / (h - 1) - 1
        p_pts_x_ = 2 * projected_pts[:,0] / (w - 1) - 1
        p_pts_y = p_pts_y_.reshape(h,w)
        p_pts_x = p_pts_x_.reshape(h,w)
        
    
        sampled_depth_neigh = F.grid_sample(self.depth_neigh[None], torch.cat([p_pts_x[None, ..., None], p_pts_y[None, ..., None]], dim=-1), mode="nearest", align_corners=True)
        sampled_depth_neigh_mask_ = sampled_depth_neigh[0][0] > 0
        sampled_depth_neigh_mask = sampled_depth_neigh_mask_.squeeze().reshape(-1)
        overlapped_mask = sampled_depth_neigh_mask * mask_ref


        sampled_pts_2 = depth_to_3d(sampled_depth_neigh, self.intr_mat_tensor[None], normalize_points=False)
        sampled_pts_2_reshaped = sampled_pts_2.squeeze().permute(1, 2, 0).reshape(-1, 3)
        
        p2_sin = torch.abs(torch.norm(sampled_pts_2_reshaped, dim=1)) * \
            torch.sin(
                torch.arccos(
                    torch.div(
                        torch.einsum('ij,j->i', sampled_pts_2_reshaped,cam_center_1_2), 
                        (torch.norm(cam_center_1_2) * torch.norm(sampled_pts_2_reshaped, dim=1)) + 1e-6)))


        sampled_img_neigh = F.grid_sample(self.img_neigh, torch.cat([p_pts_x[None, ..., None], p_pts_y[None, ..., None]], dim=-1), mode="bilinear", align_corners=True)
        
        sampled_img_neigh_reshaped = sampled_img_neigh[0].permute(1,2,0).reshape(-1,3)
        img_ref_reshaped = self.img_ref[0].permute(1,2,0).reshape(-1,3)
        
        self.img_ref.shape

        flow_loss = torch.nanmean(torch.sqrt(pix_diff[:,0][overlapped_mask] * pix_diff[:,0][overlapped_mask] + \
                                     pix_diff[:,1][overlapped_mask] * pix_diff[:,1][overlapped_mask]))
        depth_loss = torch.nanmean(torch.abs(p1_sin[overlapped_mask] - p2_sin[overlapped_mask]))

        photometric_loss = torch.nanmean(torch.abs(img_ref_reshaped[overlapped_mask] - sampled_img_neigh_reshaped[overlapped_mask]))

        
        if self.status == 0:
            depth_weight = 0
            photometric_weight = 0
            if loss_change < self.threshold:
                self.status = 1
        else:
            depth_weight = self.depth_weight
            photometric_weight = 3 * self.depth_weight
        
        
        if torch.isnan(depth_loss):
            loss = flow_loss
        else:
            loss = flow_loss + depth_weight * depth_loss + photometric_weight * photometric_loss

        return loss, self.status