# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import sys
from argparse import ArgumentParser

from trainer.ma3dgs_trainer import MAGaussianTrainer
from arguments import ModelParams, PipelineParams, OptimizationParams

from datetime import datetime

if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args(sys.argv[1:])
    model_cfg = lp.extract(args)
    pipe_cfg = pp.extract(args)
    optim_cfg = op.extract(args)

    '''     
     - model_cfg
    ['data_device', 'data_type', 'depth_model_type', 'eval', 'images', 'mode', 'model_path', 'resolution', 'rot_type', 'sh_degree', 'source_path', 'traj_opt', 'view_dependent', 'white_background']
    
     - pipe_cfg
    ['compute_cov3D_python', 'convert_SHs_python', 'debug', 'distortion', 'expname', 'init_mode', 'interval', 'refine', 'use_gt_pcd', 'use_mask', 'use_mono', 'use_ref_img', 'use_sampon']

     - optim_cfg
    ['densification_interval', 'densify_from_iter', 'densify_grad_threshold', 'densify_interval', 'densify_until_iter', 'depth_loss_type', 'feature_lr', 'iterations', 'lambda_depth', 'lambda_dist_2nd_loss', 'lambda_dssim', 'lambda_pc', 'lambda_rgb_s', 'match_method', ...]
    '''

    data_path = model_cfg.source_path
    trainer = MAGaussianTrainer(data_path, model_cfg, pipe_cfg, optim_cfg)
    start_time = datetime.now()

    if model_cfg.mode == "train":
        trainer.train_from_progressive()

    end_time = datetime.now()
    print('Duration: {}'.format(end_time - start_time))
