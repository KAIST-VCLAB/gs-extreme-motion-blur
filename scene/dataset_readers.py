# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr

import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud
import cv2
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    intrinsics: np.array
    image_path: str
    image_name: str
    width: int
    height: int

class nrgbdCameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    depth: np.array
    intrinsics: np.array
    image_path: str
    image_name: str
    width: int
    height: int

class syntheticCameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    depth: np.array
    intrinsics: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    
class AzureCameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    depth: np.array
    intrinsics: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    original_intrinsics: np.array
    distortion_params: np.array

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def azureCameras(cam_intrinsics, images_folder):
    import natsort
    img_list = natsort.natsorted(os.listdir(images_folder))
    cam_infos = []

    kernel = np.ones((3,3), np.uint8)

    for idx, img_name in enumerate(img_list):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(img_list)))
        sys.stdout.flush()

        # extr = cam_extrinsics[key]
        intr = cam_intrinsics[1]
        height = intr.height
        width = intr.width

        uid = 1
        R = np.eye(3)
        T = np.zeros(3)

        if intr.model == "SIMPLE_PINHOLE" or intr.model == "SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array(
                [[focal_length_x, 0, width/2], [0, focal_length_x, height/2], [0, 0, 1]])
            
        elif intr.model == "Azure":
            cx = intr.intrinsic[0]
            cy = intr.intrinsic[1]
            focal_length_x = intr.intrinsic[2]
            focal_length_y = intr.intrinsic[3]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            K = np.array([[focal_length_x, 0, cx], [0, focal_length_y, cy], [0, 0, 1]])
            
            # New K
            intr_mat, roi = cv2.getOptimalNewCameraMatrix(K, intr.params, (height, width), 0)

        elif intr.model == "synthetic":
            cx = intr.intrinsic[0]
            cy = intr.intrinsic[1]
            focal_length_x = intr.intrinsic[2]
            focal_length_y = intr.intrinsic[3]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array([[focal_length_x, 0, cx], [0, focal_length_y, cy], [0, 0, 1]])

        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array(
                [[focal_length_x, 0, width/2], [0, focal_length_y, height/2], [0, 0, 1]])
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(img_name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)

        # depth_path = os.path.join(Path(images_folder).parents[0], "depth", img_name.split(".")[0] + ".exr")  

        if intr.model == "Azure":            
            depth_path = os.path.join(Path(images_folder).parents[0], "depth", "depth_" + img_name.split(".")[0].split("_")[1] + ".exr")  
            depth = cv2.imread(depth_path, -1) / 1000.0
            image = cv2.undistort(np.asarray(image), K, intr.params, None, intr_mat)  # type: ignore
            image = Image.fromarray(image)

            depth = cv2.undistort(np.asarray(depth), K, intr.params, None, intr_mat)  # type: ignore
            mask = (depth > 0) * 1
            depth_erosion_mask = cv2.erode(mask.astype(np.float32), kernel, iterations=2)
            depth_erosion_mask_bool = depth_erosion_mask == 1
            depth[~depth_erosion_mask_bool] = 0
            depth = Image.fromarray(depth)

            cam_info = AzureCameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, depth=depth, intrinsics=intr_mat, image_path=image_path, image_name=image_name, width=width, height=height, original_intrinsics=K, distortion_params=intr.params)

        elif intr.model == "synthetic":
            depth_path = os.path.join(Path(images_folder).parents[0], "depth", img_name.split(".")[0] + ".exr")  
            depth = cv2.imread(depth_path, -1)
            mask = (depth > 0) * 1
            depth_erosion_mask = cv2.erode(mask.astype(np.float32), kernel, iterations=2)
            depth_erosion_mask_bool = depth_erosion_mask == 1
            depth[~depth_erosion_mask_bool] = 0
            depth = Image.fromarray(depth)

            cam_info = syntheticCameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, depth=depth, intrinsics=intr_mat, image_path=image_path, image_name=image_name, width=width, height=height)
        else:
            cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, intrinsics=intr_mat, image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos


def nrgbdCameras(cam_intrinsics, images_folder):
    import natsort
    img_list = natsort.natsorted(os.listdir(images_folder))
    cam_infos = []

    for idx, img_name in enumerate(img_list):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(img_list)))
        sys.stdout.flush()

        # extr = cam_extrinsics[key]
        intr = cam_intrinsics[1]
        height = intr.height
        width = intr.width

        uid = 1
        R = np.eye(3)
        T = np.zeros(3)

        if intr.model == "SIMPLE_PINHOLE" or intr.model == "SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array(
                [[focal_length_x, 0, width/2], [0, focal_length_x, height/2], [0, 0, 1]])
            
        elif intr.model == "nrgbd":
            cx = intr.intrinsic[0]
            cy = intr.intrinsic[1]
            focal_length_x = intr.intrinsic[2]
            focal_length_y = intr.intrinsic[3]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array([[focal_length_x, 0, cx], [0, focal_length_y, cy], [0, 0, 1]])

        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array(
                [[focal_length_x, 0, width/2], [0, focal_length_y, height/2], [0, 0, 1]])
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(img_name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)

        depth_path = os.path.join(Path(images_folder).parents[0], "depth", "depth_" + img_name.split(".")[0].split("_")[1] + ".exr")  
        depth = cv2.imread(depth_path, -1) / 1000.0

        if intr.model == "nrgbd":

            depth = Image.fromarray(depth)

            cam_info = nrgbdCameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, depth=depth, intrinsics=intr_mat, image_path=image_path, image_name=image_name, width=width, height=height)
        else:
            cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, intrinsics=intr_mat, image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos

def syntheticCameras(cam_intrinsics, images_folder):
    import natsort
    img_list = natsort.natsorted(os.listdir(images_folder))
    cam_infos = []

    for idx, img_name in enumerate(img_list):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(img_list)))
        sys.stdout.flush()

        # extr = cam_extrinsics[key]
        intr = cam_intrinsics[1]
        height = intr.height
        width = intr.width

        uid = 1
        R = np.eye(3)
        T = np.zeros(3)

        if intr.model == "SIMPLE_PINHOLE" or intr.model == "SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array(
                [[focal_length_x, 0, width/2], [0, focal_length_x, height/2], [0, 0, 1]])
            
        elif intr.model == "synthetic":
            cx = intr.intrinsic[0]
            cy = intr.intrinsic[1]
            focal_length_x = intr.intrinsic[2]
            focal_length_y = intr.intrinsic[3]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array([[focal_length_x, 0, cx], [0, focal_length_y, cy], [0, 0, 1]])

        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array(
                [[focal_length_x, 0, width/2], [0, focal_length_y, height/2], [0, 0, 1]])
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(img_name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)

        depth_path = os.path.join(Path(images_folder).parents[0], "depth", img_name.split(".")[0] + ".exr")  
        depth = cv2.imread(depth_path, -1)

        if intr.model == "synthetic":
            depth[depth > 100] = 0
            depth = Image.fromarray(depth)

            cam_info = syntheticCameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, depth=depth, intrinsics=intr_mat, image_path=image_path, image_name=image_name, width=width, height=height)
            
        else:
            cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, intrinsics=intr_mat, image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write(
            "Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)
        if intr.model == "SIMPLE_PINHOLE" or intr.model == "SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array(
                [[focal_length_x, 0, width/2], [0, focal_length_x, height/2], [0, 0, 1]])
        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
            intr_mat = np.array(
                [[focal_length_x, 0, width/2], [0, focal_length_y, height/2], [0, 0, 1]])
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)
        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, intrinsics=intr_mat,
                              image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'],
                       vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def readColmapSceneInfo(path, images, eval, llffhold=8):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

        '''
        cam_intrinsics.values()
        dict_values([Camera(id=1, model='SIMPLE_PINHOLE', width=960, height=540, params=array([582.94294726, 480.        , 270.        ]))])
        '''

    reading_dir = "images" if images == None else images
    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))
    cam_infos = sorted(cam_infos_unsorted.copy(), key=lambda x: x.image_name)

    if eval:
        sample_rate = 2 if "Family" in path else 8
        ids = np.arange(len(cam_infos))
        i_test = ids[int(sample_rate/2)::sample_rate]
        i_train = np.array([i for i in ids if i not in i_test])
        train_cam_infos = [cam_infos[i] for i in i_train]
        test_cam_infos = [cam_infos[i] for i in i_test]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            # R is stored transposed due to 'glm' in CUDA code
            R = np.transpose(w2c[:3, :3])
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array(
                [1, 1, 1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:, :, :3] * norm_data[:, :,
                                                  3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                                        image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))

    return cam_infos

def readCamerasFromTransforms_azure(path, transformsfile, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)

        w = contents["w"]
        h = contents["h"]
        cx = contents["cx"]
        cy = contents["cy"]
        fl_x = contents["fl_x"]
        fl_y = contents["fl_y"]

        k1 = contents["k1"]
        k2 = contents["k2"]
        k3 = contents["k3"]
        k4 = contents["k4"]
        k5 = contents["k5"]
        k6 = contents["k6"]
        p1 = contents["p1"]
        p2 = contents["p2"]

        intrinsic_params = np.array(
            [
                cx, cy, fl_x, fl_y
            ]
        )
        distortion_params = np.array(
            [
                k1, k2, p1, p2, k3, k4, k5, k6
            ]
        )


        import collections
        AzureCamera = collections.namedtuple(
            "Camera", ["model", "width", "height", "intrinsic", "params"])

        cameras = {}
        cameras[1] = AzureCamera(model="Azure", width=w, height=h, intrinsic=intrinsic_params,params=distortion_params)

        return cameras

def readCamerasFromTransforms_tum():

    w = 640
    h = 480
    cx = 319.5
    cy = 239.5
    fl_x = 525.0
    fl_y = 525.0


    intrinsic_params = np.array(
            [
                cx, cy, fl_x, fl_y
            ]
        )

    import collections
    syntheticCamera = collections.namedtuple(
        "Camera", ["model", "width", "height", "intrinsic"])

    cameras = {}
    cameras[1] = syntheticCamera(model="synthetic", width=w, height=h, intrinsic=intrinsic_params)

    return cameras

def readCamerasFromTransforms_synthetic(path):
    camera_json_path = os.path.join(path, "camera.json")
    with open(camera_json_path) as json_file:
        contents = json.load(json_file)

    w = int(contents["img_w_px"])
    h = int(contents["img_h_px"])
    cx = float(contents["cx_px"])
    cy = float(contents["cy_px"])
    fl_x = float(contents["fx_px"])
    fl_y = float(contents["fy_px"])

    intrinsic_params = np.array(
            [
                cx, cy, fl_x, fl_y
            ]
        )

    import collections
    syntheticCamera = collections.namedtuple(
        "Camera", ["model", "width", "height", "intrinsic"])

    cameras = {}
    cameras[1] = syntheticCamera(model="synthetic", width=w, height=h, intrinsic=intrinsic_params)

    return cameras

def readCamerasFromTransforms_nrgbd():

    w = 640
    h = 480
    cx = w / 2
    cy = h / 2
    fl_x = 554.2562584220408
    fl_y = 554.2562584220408


    intrinsic_params = np.array(
            [
                cx, cy, fl_x, fl_y
            ]
        )

    import collections
    nrgbdCamera = collections.namedtuple(
        "Camera", ["model", "width", "height", "intrinsic"])

    cameras = {}
    cameras[1] = nrgbdCamera(model="nrgbd", width=w, height=h, intrinsic=intrinsic_params)

    return cameras


def readNerfSyntheticInfo(path, white_background, eval, extension=".png"):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)

    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")

        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(
            shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


def readAzureSceneInfo(path, images, eval, llffhold=8):
    try:
        print("Reading Test Transforms")
        if os.path.isfile(f"{path}/full_data.json"):
            cam_intrinsics = readCamerasFromTransforms_azure(path, "full_data.json") # Azure Kinect
        elif os.path.isfile(f"{path}/camera.json"):
            cam_intrinsics = readCamerasFromTransforms_synthetic(path) # Azure Kinect
        else:
            cam_intrinsics = readCamerasFromTransforms_azure(path, "camera.json") # Azure Kinect

    except:

        try:
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
            cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
        except:
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
            cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    '''
    cam_intrinsics.values()
    dict_values([Camera(id=1, model='SIMPLE_PINHOLE', width=960, height=540, params=array([582.94294726, 480.        , 270.        ]))])
    '''

    reading_dir = "images" if images == None else images
    cam_infos = azureCameras(cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))

    if eval:
        sample_rate = 8
        ids = np.arange(len(cam_infos))
        i_test = ids[int(sample_rate/2)::sample_rate]
        i_train = np.array([i for i in ids if i not in i_test])
        train_cam_infos = [cam_infos[i] for i in i_train]
        test_cam_infos = [cam_infos[i] for i in i_test]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    pcd = None
    nerf_normalization = None
    ply_path = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


def readNRGBDSceneInfo(path, images, eval, llffhold=8):


    try:
        print("Reading Test Transforms")
        cam_intrinsics = readCamerasFromTransforms_nrgbd() # Neural RGBD

    except:

        try:
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
            cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
        except:
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
            cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    '''
    cam_intrinsics.values()
    dict_values([Camera(id=1, model='SIMPLE_PINHOLE', width=960, height=540, params=array([582.94294726, 480.        , 270.        ]))])
    '''

    reading_dir = "images" if images == None else images
    cam_infos = nrgbdCameras(cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))

    if eval:
        sample_rate = 8
        ids = np.arange(len(cam_infos))
        i_test = ids[int(sample_rate/2)::sample_rate]
        i_train = np.array([i for i in ids if i not in i_test])
        train_cam_infos = [cam_infos[i] for i in i_train]
        test_cam_infos = [cam_infos[i] for i in i_test]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    pcd = None
    nerf_normalization = None
    ply_path = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readSyntheticSceneInfo(path, images, eval, llffhold=8):


    try:
        print("Reading Test Transforms")
        cam_intrinsics = readCamerasFromTransforms_synthetic(path) # from camera.json

    except:

        try:
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
            cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
        except:
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
            cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    '''
    cam_intrinsics.values()
    dict_values([Camera(id=1, model='SIMPLE_PINHOLE', width=960, height=540, params=array([582.94294726, 480.        , 270.        ]))])
    '''

    reading_dir = "images" if images == None else images
    cam_infos = syntheticCameras(cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))

    if eval:
        sample_rate = 8
        ids = np.arange(len(cam_infos))
        i_test = ids[int(sample_rate/2)::sample_rate]
        i_train = np.array([i for i in ids if i not in i_test])
        train_cam_infos = [cam_infos[i] for i in i_train]
        test_cam_infos = [cam_infos[i] for i in i_test]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    pcd = None
    nerf_normalization = None
    ply_path = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readTumSceneInfo(path, images, eval, llffhold=8):


    try:
        print("Reading Test Transforms")
        cam_intrinsics = readCamerasFromTransforms_tum() # Neural RGBD

    except:

        try:
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
            cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
        except:
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
            cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    '''
    cam_intrinsics.values()
    dict_values([Camera(id=1, model='SIMPLE_PINHOLE', width=960, height=540, params=array([582.94294726, 480.        , 270.        ]))])
    '''

    reading_dir = "images" if images == None else images
    cam_infos = syntheticCameras(cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))

    if eval:
        sample_rate = 8
        ids = np.arange(len(cam_infos))
        i_test = ids[int(sample_rate/2)::sample_rate]
        i_train = np.array([i for i in ids if i not in i_test])
        train_cam_infos = [cam_infos[i] for i in i_train]
        test_cam_infos = [cam_infos[i] for i in i_test]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    pcd = None
    nerf_normalization = None
    ply_path = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender": readNerfSyntheticInfo,
    "azure": readAzureSceneInfo,
    "nrgbd": readNRGBDSceneInfo, 
    "synthetic" : readSyntheticSceneInfo,
    "tum" : readTumSceneInfo
}
