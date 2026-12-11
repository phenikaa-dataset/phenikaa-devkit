"""
Tutorial 09: Create a video with 3D box projections on all cameras for the entire sequence.
Uses parallel processing for efficiency.

Renders every sequence inside MINI_DATASET_ROOT (or only SEQUENCE_NAMES) and saves
each video to MINI_DATASET_ROOT as <SEQUENCE_NAME>_projected_3d_box_5x2.mp4.
The E2E future trajectory (band, bars, 1s..5s labels) is drawn on TRAJ_CAMERA.

Camera models: Brown–Conrady 5D (~60°), rational 8D (~120°), Kannala–Brandt fisheye.
"""

import cv2
import numpy as np
import json
import re
import sys
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Configuration
DEVKIT_ROOT = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Phenikaa-Devkit")
MINI_DATASET_ROOT = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Mini Dataset")
# Sequence folder names inside MINI_DATASET_ROOT to render. None = every sequence folder.
SEQUENCE_NAMES = None

# Source sequences with 25 s of ego poses (250 x .json), so frames up to second 20
# still have a full 5 s future. Looked up by the sequence's first timestamp; falls
# back to the 20 s poses in the Mini Dataset if not found.
SOURCE_ROOT = Path("/media/z/SSD_4T_11/11_11_2026_All_Sequences")

# Phenikaa VF8-class ego (mm) — origin (ego / base_link) at rear axle centre, on the ground
VEHICLE_MM = {
    "wheel_radius": 347.5,
    "wheel_width": 235.0,
    "wheel_base": 2950.0,
    "wheel_tread": 1654.0,
    "front_overhang": 854.0,
    "rear_overhang": 946.0,
    "left_overhang": 283.0,
    "right_overhang": 283.0,
    "vehicle_height": 2040.0,
}
VEHICLE_FRONT_X = (VEHICLE_MM["wheel_base"] + VEHICLE_MM["front_overhang"]) / 1000.0  # m, base_link -> bumper
VEHICLE_WIDTH = (VEHICLE_MM["wheel_tread"] + VEHICLE_MM["left_overhang"]
                 + VEHICLE_MM["right_overhang"]) / 1000.0  # m
GROUND_Z = 0.0  # origin is on the ground

# Pinhole: undistort with balance. Fisheye: keep distorted.
BALANCE = 0.5  # pinhole only (0.0 = crop, 1.0 = keep FOV)

# Calibration
CALIB_ROOT = DEVKIT_ROOT / "calib information"
INTRINSIC_JSON = CALIB_ROOT / "Camera_Intrinsics.json"
EXTRINSIC_JSON = CALIB_ROOT / "Sensor_Extrinsics.json"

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

# E2E future trajectory (drawn only on TRAJ_CAMERA)
TRAJ_CAMERA = "CAM_P_F"
DATASET_HZ = 10              # ego_pose / frame rate
FUTURE_SECONDS = 5.0         # horizon of the future path
TRAJ_HALF_WIDTH = VEHICLE_WIDTH / 2  # m, band = vehicle width
TRAJ_NEAR = 4.0              # m, drop points closer than this to the camera
                             # (for CAM_P_F, ground nearer than ~4 m is below the image)
TRAJ_BAND_COLOR = (230, 230, 150)  # BGR, light cyan
TRAJ_ALPHA = 0.35
DOT_EVERY_SECONDS = 0.5
TRAJ_EDGE_THICKNESS = 4      # px at full camera resolution (cell is ~1/5 scale)
TRAJ_EDGE_COLOR = (255, 240, 170)  # BGR light cyan band edges
TRAJ_DOT_RADIUS = 6          # px at full camera resolution
TRAJ_LINE_COLOR = (255, 255, 255)  # BGR dots / labels
TRAJ_LINE_ALPHA = 0.6        # opacity for edges, dots, bars, labels
TRAJ_BAR_COLOR = (255, 240, 170)  # BGR light cyan cross-bar every 0.5 s
TRAJ_BAR_THICKNESS = 4
TRAJ_TEXT_SCALE = 1.2        # labels 1s..5s at each second
TRAJ_TEXT_THICKNESS = 2
TRAJ_TEXT_SIZE = 22          # approx. text height in px (for vertical centring)
TRAJ_TEXT_OFFSET = 20        # px to the right of the centre point

# Timestamps look like 1761305266-099746943.jpg
TIMESTAMP_PATTERN = re.compile(r"(\d{10}-\d{9})\.jpg")
MAX_WORKERS = max(1, multiprocessing.cpu_count() - 1)


def load_pose_file(path):
    """3x4 pose (ego -> world): .json = nested 3x4 list, .txt = 12 numbers row-major."""
    if path.suffix == ".json":
        with open(path) as fh:
            vals = np.array(json.load(fh), dtype=np.float64)
    else:
        vals = np.loadtxt(path, dtype=np.float64)
    T = np.eye(4)
    T[:3, :4] = vals.reshape(3, 4)
    return T


def find_source_sequence(first_ts):
    """Source sequence (250 poses = 25 s) whose folder is named by the first timestamp."""
    if SOURCE_ROOT.is_dir():
        for ds in sorted(SOURCE_ROOT.iterdir()):
            cand = ds / first_ts
            if (cand / "ego_pose").is_dir():
                return cand
    return None


def load_all_poses(seq_folder, first_ts):
    """Returns (name -> index, list of 4x4 poses), preferring the 25 s source poses."""
    src = find_source_sequence(first_ts)
    if src is not None:
        files = sorted((src / "ego_pose").glob("*.json"))
        print(f"Poses: {len(files)} from {src}")
    else:
        files = sorted((seq_folder / "ego_pose").glob("*.txt"))
        print(f"WARNING: no 25 s source found, using {len(files)} Mini Dataset poses")
    index = {f.stem: i for i, f in enumerate(files)}
    return index, [load_pose_file(f) for f in files]


def future_trajectory(i, poses):
    """Path of the front-centre of the vehicle (bumper) for the next FUTURE_SECONDS,
    expressed in the ego (base_link) frame at pose index i. Starts at the bumper."""
    T_inv = np.linalg.inv(poses[i])
    front = np.array([VEHICLE_FRONT_X, 0.0, 0.0, 1.0])
    last = min(i + int(round(FUTURE_SECONDS * DATASET_HZ)), len(poses) - 1)
    return np.array([(T_inv @ poses[j] @ front)[:3] for j in range(i, last + 1)])


def draw_future_band(img, traj_ego, proj_K, proj_D, Rt, ground_z):
    if len(traj_ego) < 2:  # last frames of the sequence have no future
        return
    pts = traj_ego.copy()
    pts[:, 2] = ground_z

    # Lateral direction from neighbouring samples (fallback: forward +x)
    d = np.gradient(pts[:, :2], axis=0)
    norms = np.linalg.norm(d, axis=1, keepdims=True)
    d = np.where(norms > 1e-6, d / np.maximum(norms, 1e-6), np.array([1.0, 0.0]))
    n = np.stack([-d[:, 1], d[:, 0]], axis=1)

    left = pts.copy();   left[:, :2] += n * TRAJ_HALF_WIDTH
    right = pts.copy();  right[:, :2] -= n * TRAJ_HALF_WIDTH

    def to_cam(P):
        return (Rt[:, :3] @ P.T + Rt[:, 3:]).T  # (K, 3) camera coords

    def project(Pc):
        uv, _ = cv2.projectPoints(Pc.reshape(-1, 1, 3).astype(np.float64),
                                  np.zeros((3, 1)), np.zeros((3, 1)), proj_K, proj_D)
        return np.round(uv.reshape(-1, 2)).astype(np.int32)

    Cc, Cl, Cr = to_cam(pts), to_cam(left), to_cam(right)
    # Every vertex (centre AND both edges) must be in front of the camera; a
    # vertex behind the camera projects to the sky/bottom and creates wedges.
    keep = (Cc[:, 2] > TRAJ_NEAR) & (Cl[:, 2] > TRAJ_NEAR) & (Cr[:, 2] > TRAJ_NEAR)
    if keep.sum() < 2:
        return

    # Filled band (semi-transparent)
    poly = np.vstack([project(Cl[keep]), project(Cr[keep])[::-1]]).reshape(-1, 1, 2)
    overlay = img.copy()
    cv2.fillPoly(overlay, [poly], TRAJ_BAND_COLOR)
    img[:] = cv2.addWeighted(overlay, TRAJ_ALPHA, img, 1 - TRAJ_ALPHA, 0)

    # Edges, waypoint dots, cross-bars and labels: drawn on a layer and
    # blended with pastel opacity (no outlines)
    layer = img.copy()
    left_uv = project(Cl[keep]).reshape(-1, 1, 2)
    right_uv = project(Cr[keep]).reshape(-1, 1, 2)
    cv2.polylines(layer, [left_uv], False, TRAJ_EDGE_COLOR, TRAJ_EDGE_THICKNESS)
    cv2.polylines(layer, [right_uv], False, TRAJ_EDGE_COLOR, TRAJ_EDGE_THICKNESS)
    step = max(1, int(round(DATASET_HZ * DOT_EVERY_SECONDS)))
    sec_every = max(1, int(round(DATASET_HZ * 1.0)))  # one label per second
    for k in range(step, len(pts), step):
        if not keep[k]:
            continue
        u, v = project(Cc[k:k + 1])[0]
        # Cross-bar across the band at every 0.5 s waypoint
        bl = project(Cl[k:k + 1])[0]
        br = project(Cr[k:k + 1])[0]
        cv2.line(layer, (int(bl[0]), int(bl[1])), (int(br[0]), int(br[1])),
                 TRAJ_BAR_COLOR, TRAJ_BAR_THICKNESS)
        cv2.circle(layer, (int(u), int(v)), TRAJ_DOT_RADIUS, TRAJ_LINE_COLOR, -1)
        # Time label (1s..5s) at whole seconds, beside the centre point
        if k % sec_every == 0:
            label = f"{k // sec_every}s"
            pos = (int(u) + TRAJ_TEXT_OFFSET, int(v) + TRAJ_TEXT_SIZE // 3)
            cv2.putText(layer, label, pos, cv2.FONT_HERSHEY_SIMPLEX, TRAJ_TEXT_SCALE,
                        TRAJ_LINE_COLOR, TRAJ_TEXT_THICKNESS, cv2.LINE_AA)
    img[:] = cv2.addWeighted(layer, TRAJ_LINE_ALPHA, img, 1 - TRAJ_LINE_ALPHA, 0)


# Processing function (all sequence-specific data comes in through args)
def process_camera(args):
    cam_idx, cam_name, ts, annotations, traj_ego, camera_root, ground_z = args
    jpg_path = camera_root / cam_name / f"{ts}.jpg"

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

    if traj_ego is not None:
        draw_future_band(out_img, traj_ego, proj_K, proj_D, Rt, ground_z)

    resized = cv2.resize(out_img, (CELL_WIDTH, CELL_HEIGHT), interpolation=cv2.INTER_AREA)
    return (x_start, y_start, cam_name, resized, False)


def render_sequence(seq_folder, executor):
    camera_root = seq_folder / "camera"
    label_root = seq_folder / "label"
    pose_root = seq_folder / "ego_pose"
    output_video = MINI_DATASET_ROOT / f"{seq_folder.name.replace(' ', '_')}_projected_3d_box_5x2.mp4"

    # Timestamps
    ref_folder = camera_root / CAMERAS[0]
    timestamps = sorted({m.group(1) for f in ref_folder.glob("*.jpg")
                         if (m := TIMESTAMP_PATTERN.match(f.name))})

    # Ego poses (25 s, indexed by timestamp); ground is z = 0 (origin on the ground)
    pose_index, poses = load_all_poses(seq_folder, timestamps[0])
    ground_z = GROUND_Z

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(str(output_video), fourcc, FPS, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

    for frame_idx, ts in enumerate(timestamps):
        print(f"[{seq_folder.name}] Processing frame {frame_idx + 1}/{len(timestamps)} → {ts}",
              end="\r")

        ann_path = label_root / f"{ts}.txt"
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
                        annotations.append({'x': x, 'y': y, 'z': z, 'l': l, 'w': w, 'h': h,
                                            'yaw': yaw, 'class_name': class_name})

        traj = future_trajectory(pose_index[ts], poses)
        tasks = [(idx, cam, ts, annotations, traj if cam == TRAJ_CAMERA else None,
                  camera_root, ground_z)
                 for idx, cam in enumerate(CAMERAS)]

        canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
        canvas[:] = (30, 30, 30)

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
    print(f"\nSaved: {output_video}")


def find_sequences():
    """Sequence folders that contain camera/, label/ and ego_pose/."""
    if SEQUENCE_NAMES is not None:
        return [MINI_DATASET_ROOT / name for name in SEQUENCE_NAMES]
    return sorted(
        d for d in MINI_DATASET_ROOT.iterdir()
        if d.is_dir() and all((d / sub).is_dir() for sub in ("camera", "label", "ego_pose"))
    )


if __name__ == "__main__":
    # Optional: python 09_all_projections_to_video.py "PARKING AREA" "NIGHT TIME"
    if len(sys.argv) > 1:
        sequences = [MINI_DATASET_ROOT / name for name in sys.argv[1:]]
    else:
        sequences = find_sequences()
    print(f"Rendering {len(sequences)} sequence(s) into {MINI_DATASET_ROOT}")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for seq in sequences:
            render_sequence(seq, executor)
    print("\nVideo created with 3D box projections for all sequences.")
