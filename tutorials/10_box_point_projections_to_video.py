"""
Tutorial 10: Create a video with both 3D boxes and LiDAR points projected on all cameras.
Uses parallel processing, this process might take longer time.

Camera models: Brown–Conrady 5D (~60°), rational 8D (~120°), Kannala–Brandt fisheye.
"""

import cv2
import numpy as np
import json
import re
import laspy
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Configuration
DEVKIT_ROOT = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Phenikaa-Devkit")
SEQUENCE_FOLDER = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Mini Dataset/TWILIGHT ON BRIDGE")
CAMERA_ROOT = SEQUENCE_FOLDER / "camera"
LABEL_ROOT = SEQUENCE_FOLDER / "label"
LIDAR_ROOT = SEQUENCE_FOLDER / "lidar"

# Pinhole: undistort with balance. Fisheye: keep distorted.
BALANCE = 0.5  # pinhole only (0.0 = crop, 1.0 = keep FOV)

# Calibration
CALIB_ROOT = DEVKIT_ROOT / "calib information"
INTRINSIC_JSON = CALIB_ROOT / "Camera_Intrinsics.json"
EXTRINSIC_JSON = CALIB_ROOT / "Sensor_Extrinsics.json"

RESULT_ROOT = DEVKIT_ROOT / "results"
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

sequence_name = SEQUENCE_FOLDER.name.replace(" ", "_")
OUTPUT_VIDEO = RESULT_ROOT / f"{sequence_name}_boxes_and_points_5x2.mp4"
FPS = 10

# Grid
GRID_COLS = 5
GRID_ROWS = 2
OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 720
CELL_WIDTH = OUTPUT_WIDTH // GRID_COLS  # 384
CELL_HEIGHT = OUTPUT_HEIGHT // GRID_ROWS  # 360

# Cameras
CAMERAS = [
    "CAM_P_L", "CAM_P_FL", "CAM_P_F", "CAM_P_FR", "CAM_P_R",
    "CAM_P_B", "CAM_F_L", "CAM_F_F", "CAM_F_R", "CAM_F_B"
]

CLASS_COLORS = {
    'Car': (0, 255, 255),
    'Rider': (0, 255, 0),
    'Pedestrian': (0, 0, 255)
}

# Load calibrations
with open(INTRINSIC_JSON) as f:
    INTRINSICS = json.load(f)
with open(EXTRINSIC_JSON) as f:
    EXTRINSICS = json.load(f)

# Text
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.8
font_thickness = 1
text_color = (255, 255, 255)
padding_left = 12
padding_top = 40
ts_font_scale = 0.8
ts_thickness = 1
ts_color = (255, 255, 255)

# Depth colors
DEPTH_BINS = np.arange(0, 300, 10)
DEPTH_COLORS = [(255,255,0), (0,255,0), (0,0,255), (0,255,255), (255,0,255)] * 6
DEPTH_COLORS = DEPTH_COLORS[:len(DEPTH_BINS)-1]


# Processing function
def process_camera(args):
    cam_idx, cam_name, ts, annotations, points = args
    jpg_path = CAMERA_ROOT / cam_name / f"{ts}.jpg"

    row = cam_idx // GRID_COLS
    col = cam_idx % GRID_COLS
    x_start = col * CELL_WIDTH
    y_start = row * CELL_HEIGHT

    if not jpg_path.exists():
        return (x_start, y_start, cam_name, None, True)

    img = cv2.imread(str(jpg_path))
    if img is None:
        return (x_start, y_start, cam_name, None, True)

    h, w = img.shape[:2]
    cam_data = INTRINSICS[cam_name]
    K = np.array(cam_data["camera_matrix"], dtype=np.float64).reshape(3, 3)
    D_raw = np.array(cam_data["distortion_coefficients"], dtype=np.float64).reshape(-1)
    camera_model = cam_data.get("camera_model", "").lower()

    if cam_name.startswith("CAM_F") or "kannala" in camera_model or "fisheye" in camera_model:
        is_fisheye = True
        D = np.zeros((4, 1), dtype=np.float64)
        D[:min(4, len(D_raw)), 0] = D_raw[:4]
    elif "rational" in camera_model or len(D_raw) >= 8:
        is_fisheye = False
        D = np.zeros((8, 1), dtype=np.float64)
        D[:min(8, len(D_raw)), 0] = D_raw[:8]
    else:
        is_fisheye = False
        D = np.zeros((5, 1), dtype=np.float64)
        D[:min(5, len(D_raw)), 0] = D_raw[:5]

    Rt = np.array(EXTRINSICS[cam_name], dtype=np.float64)[:3, :]
    undistort = not is_fisheye  # fisheye → distorted; pinhole → undistort
    balance = float(np.clip(BALANCE, 0.0, 1.0))

    if undistort:
        proj_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=balance)
        map1, map2 = cv2.initUndistortRectifyMap(
            K, D, np.eye(3), proj_K, (w, h), cv2.CV_16SC2
        )
        img = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
        proj_D = np.zeros_like(D)
    else:
        proj_K = K.copy()
        proj_D = D.copy()

    out_img = img.copy()
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)

    # Project boxes
    for obj in annotations:
        corners = np.array([
            [-obj['l']/2, -obj['w']/2, -obj['h']/2], [obj['l']/2, -obj['w']/2, -obj['h']/2],
            [obj['l']/2, obj['w']/2, -obj['h']/2], [-obj['l']/2, obj['w']/2, -obj['h']/2],
            [-obj['l']/2, -obj['w']/2, obj['h']/2], [obj['l']/2, -obj['w']/2, obj['h']/2],
            [obj['l']/2, obj['w']/2, obj['h']/2], [-obj['l']/2, obj['w']/2, obj['h']/2]
        ])

        rot = R.from_euler('z', obj['yaw']).as_matrix()
        corners = (rot @ corners.T).T + [obj['x'], obj['y'], obj['z']]
        corners_hom = np.hstack((corners, np.ones((8,1)))).T
        corners_cam = Rt @ corners_hom

        if np.any(corners_cam[2, :] <= 0.1):
            continue

        pts = corners_cam[:3, :].T[:, np.newaxis].astype(np.float64)

        if is_fisheye and not undistort:
            uv, _ = cv2.fisheye.projectPoints(pts, rvec, tvec, proj_K, proj_D)
        else:
            uv, _ = cv2.projectPoints(pts, rvec, tvec, proj_K, proj_D)

        uv = np.round(uv.reshape(-1, 2)).astype(np.int32)

        color = CLASS_COLORS[obj['class_name']]
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        for i, j in edges:
            cv2.line(out_img, tuple(uv[i]), tuple(uv[j]), color, 2)

    # Project points
    if len(points) > 0:
        points_hom = np.hstack((points, np.ones((len(points), 1))))
        points_cam = (Rt @ points_hom.T).T
        valid = points_cam[:, 2] > 0.1
        points_cam = points_cam[valid]

        dist_cam = np.linalg.norm(points_cam, axis=1)
        bin_indices = np.digitize(dist_cam, DEPTH_BINS) - 1
        bin_indices = np.clip(bin_indices, 0, len(DEPTH_COLORS) - 1)

        obj_pts = points_cam[:, np.newaxis, :].astype(np.float64)

        if is_fisheye and not undistort:
            uv, _ = cv2.fisheye.projectPoints(obj_pts, rvec, tvec, proj_K, proj_D)
        else:
            uv, _ = cv2.projectPoints(obj_pts, rvec, tvec, proj_K, proj_D)

        uv = np.round(uv.reshape(-1, 2)).astype(np.int32)

        points_layer = out_img.copy()
        for i, (u, v) in enumerate(uv):
            if 0 <= u < w and 0 <= v < h:
                color = DEPTH_COLORS[bin_indices[i]]
                cv2.circle(points_layer, (u, v), 1, color, -1)

        out_img = cv2.addWeighted(points_layer, 0.6, out_img, 1.0, 0)

    resized = cv2.resize(out_img, (CELL_WIDTH, CELL_HEIGHT), interpolation=cv2.INTER_AREA)
    return (x_start, y_start, cam_name, resized, False)

# Timestamps
ref_folder = CAMERA_ROOT / CAMERAS[0]
timestamp_pattern = re.compile(r"(\d{10}-\d{9})\.jpg")
timestamps = sorted({match.group(1) for file in ref_folder.glob("*.jpg") if (match := timestamp_pattern.match(file.name))})

# Video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_writer = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, FPS, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

MAX_WORKERS = max(1, multiprocessing.cpu_count() - 1)

frame_count = 0
for ts in timestamps:
    frame_count += 1
    print(f"Processing frame {frame_count}/{len(timestamps)} → {ts}", end="\r")

    ann_path = LABEL_ROOT / f"{ts}.txt"
    annotations = []
    if ann_path.exists():
        with open(ann_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 8:
                    continue
                x, y, z, l, w, h, yaw = map(float, parts[:7])
                class_name = ' '.join(parts[7:]).title()
                if class_name in CLASS_COLORS:
                    annotations.append({'x': x, 'y': y, 'z': z, 'l': l, 'w': w, 'h': h, 'yaw': yaw, 'class_name': class_name})

    laz_path = LIDAR_ROOT / f"{ts}.laz"
    points = np.empty((0, 3))
    if laz_path.exists():
        las = laspy.read(str(laz_path))
        points = np.vstack((las.x, las.y, las.z)).T.astype(np.float64)

    tasks = [(idx, cam, ts, annotations, points) for idx, cam in enumerate(CAMERAS)]

    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    canvas[:] = (30, 30, 30)

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_camera, task) for task in tasks]
        for future in as_completed(futures):
            x_start, y_start, cam_name, resized, is_missing = future.result()
            if resized is not None:
                canvas[y_start:y_start + CELL_HEIGHT, x_start:x_start + CELL_WIDTH] = resized

            label_color = text_color if not is_missing else (0, 0, 255)
            cv2.putText(canvas, cam_name, (x_start + padding_left, y_start + padding_top),
                        font, font_scale, label_color, font_thickness)

            if is_missing:
                cv2.putText(canvas, "MISSING", (x_start + padding_left, y_start + padding_top + 40),
                            font, font_scale, (0, 0, 255), font_thickness)

    cv2.putText(canvas, ts, (OUTPUT_WIDTH - 500, OUTPUT_HEIGHT - 30),
                font, ts_font_scale, ts_color, ts_thickness)

    video_writer.write(canvas)

video_writer.release()
print("\nVideo created with boxes and points.")
