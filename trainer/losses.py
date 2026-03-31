# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import torch
from torch import nn


class Loss(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg

    def forward(self, rgb_pred, rgb_gt, alpha, depth_pred=None, depth_gt=None,
                rgb_loss_type='l1', **kwargs):

        depth_mask = depth_gt > 0        
        lambda_depth = self.cfg.lambda_depth        
        depth_loss = torch.mean(torch.abs(depth_pred[0] - depth_gt)[depth_mask])

        loss = lambda_depth * depth_loss

        return loss