import os
import argparse
import numpy as np
import json
from evo.core import metrics, trajectory
from evo.core.metrics import PoseRelation, Unit
from evo.core.trajectory import PosePath3D, PoseTrajectory3D
from evo.tools import plot
from evo.tools.plot import PlotMode
from evo.tools.settings import SETTINGS
from scene.colmap_loader import read_next_bytes
import copy


def qvec2rotmat(qvec):
    return np.array(
        [
            [
                1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
                2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2],
            ],
            [
                2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1],
            ],
            [
                2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
                2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2,
            ],
        ]
    )

def read_extrinsics_binary(path_to_model_file):    
    qvec_list = []
    tvec_list = []
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_properties = read_next_bytes(
                fid, num_bytes=64, format_char_sequence="idddddddi")
            image_id = binary_image_properties[0]
            qvec = np.array(binary_image_properties[1:5])
            tvec = np.array(binary_image_properties[5:8])
            qvec_list.append(qvec)
            tvec_list.append(tvec)
    return np.array(qvec_list), np.array(tvec_list)
    
def read_extrinsics_text(path):
    qvec_list = []
    tvec_list = []
    with open(path, "r") as fid:
        cnt = 0
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                if cnt % 2 == 0:
                    elems = line.split()
                    qvec = np.array(tuple(map(float, elems[1:5])))
                    tvec = np.array(tuple(map(float, elems[5:8])))
                    qvec_list.append(qvec)
                    tvec_list.append(tvec)
                cnt += 1
    return np.array(qvec_list), np.array(tvec_list)


def get_RT_array(qvec, tvec):
    rot_mat_list = []
    for i, q in enumerate(qvec):
        rot_mat_list.append(qvec2rotmat(q))
    rt_list = []
    for i in range(len(rot_mat_list)):
        rt = np.eye(4)
        rt[0:3,0:3] = rot_mat_list[i]
        rt[0:3,3] = tvec[i]
        rt_list.append(rt)
    return np.array(rt_list)
    

def first_as_eye(RT):
    first_gt_pose = RT[0]
    align_list = []
    for i in range(len(RT)):
        align_list.append(np.linalg.inv(first_gt_pose) @ RT[i])
    return np.array(align_list)


def kabsch_umeyama(A, B):
    assert A.shape == B.shape
    n, m = A.shape

    EA = np.mean(A, axis=0)
    EB = np.mean(B, axis=0)
    VarA = np.mean(np.linalg.norm(A - EA, axis=1) ** 2)

    H = ((A - EA).T @ (B - EB)) / n
    U, D, VT = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U) * np.linalg.det(VT))
    S = np.diag([1] * (m - 1) + [d])

    R = U @ S @ VT
    c = VarA / np.trace(np.diag(D) @ S)
    t = EA - c * R @ EB

    return R, c, t


def calculate_ate(gt_pose_numpy, RT):
    R, _, t = kabsch_umeyama(gt_pose_numpy[:, 0:3, 3], RT[:, 0:3, 3])
    new_poses = np.array([t + R @ RT[i, 0:3, 3] for i in range(len(RT))])
    initial_ate = np.mean(np.linalg.norm(gt_pose_numpy[:,0:3,3] - RT[:,0:3,3], axis=1))
    return initial_ate


def evaluate_evo(poses_gt, poses_est, scale=False):
    traj_ref = PosePath3D(poses_se3=poses_gt)
    traj_est = PosePath3D(poses_se3=poses_est)    
    traj_est_aligned = copy.deepcopy(traj_est)
    traj_est_aligned.align_origin(traj_ref)

    pose_relation = metrics.PoseRelation.translation_part
    data = (traj_ref, traj_est_aligned)

    ape_metric = metrics.APE(pose_relation)
    ape_metric.process_data(data)
    ape_stat = ape_metric.get_statistic(metrics.StatisticsType.rmse)
    ape_stats = ape_metric.get_all_statistics()
    
    pose_relation = metrics.PoseRelation.translation_part
    rpe_metric = metrics.RPE(pose_relation)
    rpe_metric.process_data(data)
    rpe_stat_t = rpe_metric.get_statistic(metrics.StatisticsType.rmse)
    
    pose_relation = metrics.PoseRelation.rotation_part
    rpe_metric = metrics.RPE(pose_relation)
    rpe_metric.process_data(data)
    rpe_stat_r = rpe_metric.get_statistic(metrics.StatisticsType.rmse)
    return ape_stat, rpe_stat_t, rpe_stat_r
    

def calculate_translation_error(gt_poses, pred_poses):
    gt_translation = gt_poses[:, 0:3, 3]
    pred_translation = pred_poses[:, 0:3, 3]
    translation_errors = np.linalg.norm(gt_translation - pred_translation, axis=1)
    return np.mean(translation_errors)

def calculate_rotation_error(gt_poses, pred_poses):
    rotation_errors = []
    
    for i in range(len(gt_poses)):
        gt_rotation = gt_poses[i, 0:3, 0:3]
        pred_rotation = pred_poses[i, 0:3, 0:3]
        relative_rotation = np.linalg.inv(pred_rotation) @ gt_rotation
        trace = np.trace(relative_rotation)
        
        rotation_angle = np.abs(np.arccos(np.clip((trace - 1) / 2.0, -1.0, 1.0)))        
        rotation_angle_degrees = np.degrees(rotation_angle)
        rotation_errors.append(rotation_angle_degrees)    
    return np.mean(rotation_errors)



def evaluate_pose(gt_path, target_list):    
    with open(f"{gt_path}/pose_c2w.json", "r") as f:
        pose_gt = json.load(f)

    gt_pose_list = []
    for i in range(len(pose_gt)):
        gt_matrix = np.array(list(map(float, pose_gt[str(i)].strip('[]').split(',')))).reshape(4, 4)
        gt_pose_list.append(gt_matrix)

    gt_pose_numpy = np.array(gt_pose_list)
    gt_pose_numpy[:,0:3,1] *= -1
    gt_pose_numpy[:,0:3,2] *= -1

    first_gt_pose = gt_pose_numpy[0]
    gt_align_list = []
    for i in range(len(gt_pose_numpy)):
        gt_align_list.append(np.linalg.inv(first_gt_pose) @ gt_pose_numpy[i])
    gt_pose_numpy_origin = np.array(gt_align_list)
    gt_scale = np.linalg.norm(np.max(gt_pose_numpy[:,0:3,3], axis=0) - np.min(gt_pose_numpy[:,0:3,3], axis=0))
        
    rel_gt = []
    for i in range(len(gt_pose_numpy_origin)-1):
        rel_gt.append(np.linalg.inv(gt_pose_numpy_origin[i]) @ gt_pose_numpy_origin[i+1])
    rel_gt_numpy = np.array(rel_gt)
    
    target_ATE_list = []
    target_RPE_T_list = []
    target_RPE_R_list = []
    scale_list = []
    center_list = []
    
    for j, target in enumerate(target_list):
        qvec, tvec = read_extrinsics_text(f"{target}/sparse/0/images.txt")
        RT = get_RT_array(qvec, tvec)

        new_RT = np.linalg.inv(RT)
        new_RT_origin = first_as_eye(np.linalg.inv(RT))
        
        scale_list.append(np.linalg.norm(np.max(new_RT[:,0:3,3], axis=0) - np.min(new_RT[:,0:3,3], axis=0)))
        center_list.append(new_RT[:,0:3,3].reshape(-1, 3))
        
        ate, rpe_t, rpe_r = evaluate_evo(poses_gt=gt_pose_numpy,
                            poses_est=new_RT,
                            scale=False,
                        )                          
        target_ATE_list.append(ate)
        
        rel_initial = []
        for i in range(len(new_RT_origin)-1):
            rel_initial.append(np.linalg.inv(new_RT_origin[i]) @ new_RT_origin[i+1])
        rel_initial_numpy = np.array(rel_initial)

        RPE_T = calculate_translation_error(rel_gt_numpy, rel_initial_numpy)
        RPE_R = calculate_rotation_error(rel_gt_numpy, rel_initial_numpy)
        target_RPE_T_list.append(RPE_T)
        target_RPE_R_list.append(RPE_R)
        
    for j, target in enumerate(target_list):
        print(f"ATE: {target_ATE_list[j]:.03f} RPE_T: {target_RPE_T_list[j]:.05f} RPE_R: {target_RPE_R_list[j]:.03f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate pose metrics from a target path")
    parser.add_argument(
        "--data",
        required=True,
        help="Target path used for both gt_path and target_path",
    )
    args = parser.parse_args()

    print(f"Evaluating pose metrics from: {args.data}")
    evaluate_pose(
        gt_path=args.data,
        target_list=[args.data],
    )
