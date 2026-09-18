"""
Tutorial 07: Project LiDAR points onto a single camera image.
Displays side-by-side: original image (left) and projection overlay (right).

Camera models (from Camera_Intrinsics.json):
  - pinhole ~60°  (CAM_P_F/FL/FR/B) : Brown–Conrady 5D  → cv2.projectPoints
  - pinhole ~120° (CAM_P_L/R)       : rational 8D        → cv2.projectPoints
  - fisheye       (CAM_F_*)         : Kannala–Brandt 4D  → cv2.fisheye.projectPoints
"""

import cv2
import numpy as np
import laspy
import json
from pathlib import Path

# Configuration
DEVKIT_ROOT = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Phenikaa-Devkit")
SEQUENCE_FOLDER = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Mini Dataset/COMPLEX CITY")
TIMESTAMP = "1758620949-199740887"
CAMERA = "CAM_P_F"  # Change to test other cameras

# Pinhole: undistort with balance (alpha). Fisheye: keep distorted.
BALANCE = 0.5  # pinhole only (0.0 = crop, 1.0 = keep FOV)

# data path
laz_path = SEQUENCE_FOLDER / "lidar" / f"{TIMESTAMP}.laz"
jpg_path = SEQUENCE_FOLDER / "camera" / CAMERA / f"{TIMESTAMP}.jpg"

if not jpg_path.exists():
    raise FileNotFoundError(f"Image not found: {jpg_path}")
if not laz_path.exists():
    raise FileNotFoundError(f"LiDAR not found: {laz_path}")

# Calibration
CALIB_ROOT = DEVKIT_ROOT / "calib information"
INTRINSIC_JSON = CALIB_ROOT / "Camera_Intrinsics.json"
EXTRINSIC_JSON = CALIB_ROOT / "Sensor_Extrinsics.json"

with open(INTRINSIC_JSON) as f:
    INTRINSICS = json.load(f)
with open(EXTRINSIC_JSON) as f:
    EXTRINSICS = json.load(f)

# Depth-based coloring
DEPTH_BINS = np.arange(0, 300, 10)
DEPTH_COLORS = [(255,255,0),(0,255,0),(0,0,255),(0,255,255),(255,0,255)] * 6
DEPTH_COLORS = DEPTH_COLORS[:len(DEPTH_BINS)-1]

# Load image
img = cv2.imread(str(jpg_path))
h, w = img.shape[:2]

# Load LiDAR
las = laspy.read(str(laz_path))
points = np.vstack((las.x, las.y, las.z)).T.astype(np.float64)
print(f"  → {len(points):,} points loaded")

# Camera parameters
cam_data = INTRINSICS[CAMERA]
K = np.array(cam_data["camera_matrix"], dtype=np.float64).reshape(3, 3)
D_raw = np.array(cam_data["distortion_coefficients"], dtype=np.float64).reshape(-1)
camera_model = cam_data.get("camera_model", "").lower()

# Detect model: fisheye / Brown–Conrady 5D (~60°) / rational 8D (~120°)
if CAMERA.startswith("CAM_F") or "kannala" in camera_model or "fisheye" in camera_model:
    is_fisheye = True
    D = np.zeros((4, 1), dtype=np.float64)
    D[:min(4, len(D_raw)), 0] = D_raw[:4]
    model_name = "fisheye (Kannala–Brandt 4D)"
elif "rational" in camera_model or len(D_raw) >= 8:
    is_fisheye = False
    D = np.zeros((8, 1), dtype=np.float64)
    D[:min(8, len(D_raw)), 0] = D_raw[:8]
    model_name = "pinhole rational 8D (~120°)"
else:
    is_fisheye = False
    D = np.zeros((5, 1), dtype=np.float64)
    D[:min(5, len(D_raw)), 0] = D_raw[:5]
    model_name = "pinhole Brown–Conrady 5D (~60°)"

Rt = np.array(EXTRINSICS[CAMERA], dtype=np.float64)[:3, :]
undistort = not is_fisheye  # fisheye → distorted; pinhole → undistort
balance = float(np.clip(BALANCE, 0.0, 1.0))

# Undistort pinhole only
if undistort:
    # Brown 5D and rational 8D: alpha = balance
    K_new, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=balance)
    map1, map2 = cv2.initUndistortRectifyMap(
        K, D, np.eye(3), K_new, (w, h), cv2.CV_16SC2
    )
    img = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
    proj_K = K_new
    proj_D = np.zeros_like(D)
else:
    # Fisheye distorted mode
    proj_K = K.copy()
    proj_D = D.copy()

print(f"  Using {model_name} | undistort={undistort} | balance={balance:.2f}")

# Project LiDAR points
print("Projecting LiDAR points...")
out_points = img.copy()

if len(points) > 0:
    points_hom = np.hstack((points, np.ones((len(points), 1))))
    points_cam = (Rt @ points_hom.T).T

    valid = points_cam[:, 2] > 0.1
    points_cam = points_cam[valid]

    dist_cam = np.linalg.norm(points_cam[:, :3], axis=1)
    bin_indices = np.digitize(dist_cam, DEPTH_BINS) - 1
    bin_indices = np.clip(bin_indices, 0, len(DEPTH_COLORS) - 1)

    obj_pts = points_cam[:, np.newaxis, :3].astype(np.float64)
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)

    # Distorted fisheye → fisheye.projectPoints; pinhole (undistorted) → projectPoints
    if is_fisheye and not undistort:
        uv, _ = cv2.fisheye.projectPoints(obj_pts, rvec, tvec, proj_K, proj_D)
    else:
        uv, _ = cv2.projectPoints(obj_pts, rvec, tvec, proj_K, proj_D)

    uv = uv.reshape(-1, 2).astype(int)

    valid_count = 0
    for i, (u, v) in enumerate(uv):
        if 0 <= u < w and 0 <= v < h:
            color = DEPTH_COLORS[bin_indices[i]]
            cv2.circle(out_points, (u, v), 1, color, -1)
            valid_count += 1

    print(f"  → {valid_count:,} points projected")

# Display result
fixed_size = (960, 960)
left = cv2.resize(img, fixed_size)
right = cv2.resize(out_points, fixed_size)

font = cv2.FONT_HERSHEY_SIMPLEX
cv2.putText(left, CAMERA, (30, 60), font, 1.5, (0,0,0), 4, cv2.LINE_AA)
cv2.putText(left, CAMERA, (30, 60), font, 1.5, (255,255,255), 2, cv2.LINE_AA)

preview = np.hstack((left, right))

window_name = f"{CAMERA} | Left: Undistorted (if on) | Right: LiDAR Projection | {TIMESTAMP}"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
cv2.imshow(window_name, preview)

print("\n" + "="*80)
print("Preview displayed — close window to exit")
print("="*80)

cv2.waitKey(0)
cv2.destroyAllWindows()
print("Done!")
