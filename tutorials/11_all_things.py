"""
Tutorial 11: All-in-one visualization for a single timestamp.
Generates:
- Multi-view grids (original image, projected points, projected boxes, projected points+boxes)
- Side-by-side before/after per camera
- Bird's Eye View (BEV) with boxes
Saves all results to a timestamped folder.

Camera models: Brown–Conrady 5D (~60°), rational 8D (~120°), Kannala–Brandt fisheye.
"""

import cv2
import numpy as np
import json
import laspy
from pathlib import Path
from scipy.spatial.transform import Rotation as R

# ==================== CONFIGURATION ====================
DEVKIT_ROOT = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Phenikaa-Devkit")
SEQUENCE_FOLDER = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Mini Dataset/TWILIGHT ON BRIDGE")
TIMESTAMP = "1761388836-299722910"

# Pinhole: undistort with balance. Fisheye: keep distorted.
UNDISTORT_PINHOLE = True
UNDISTORT_FISHEYE = False
BALANCE = 0.5  # pinhole only (0.0 = crop, 1.0 = keep FOV)

CALIB_ROOT = DEVKIT_ROOT / "calib information"
INTRINSIC_JSON = CALIB_ROOT / "Camera_Intrinsics.json"
EXTRINSIC_JSON = CALIB_ROOT / "Sensor_Extrinsics.json"

RESULT_ROOT = DEVKIT_ROOT / "results" / SEQUENCE_FOLDER.name / TIMESTAMP
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

# Cameras
CAMERAS = [
    "CAM_P_L", "CAM_P_FL", "CAM_P_F", "CAM_P_FR", "CAM_P_R",
    "CAM_P_B", "CAM_F_L", "CAM_F_F", "CAM_F_R", "CAM_F_B"
]

CLASS_COLORS = {
    'Car': (0, 255, 255),      # Yellow
    'Rider': (0, 255, 0),      # Green
    'Pedestrian': (0, 0, 255)  # Red
}

DEPTH_BINS = np.arange(0, 300, 10)
DEPTH_COLORS = [(255,255,0), (0,255,0), (0,0,255), (0,255,255), (255,0,255)] * 6
DEPTH_COLORS = DEPTH_COLORS[:len(DEPTH_BINS)-1]

# Load calibrations
print("Loading calibration files...")
with open(INTRINSIC_JSON) as f:
    INTRINSICS = json.load(f)
with open(EXTRINSIC_JSON) as f:
    EXTRINSICS = json.load(f)
print("Calibrations loaded.")

# ==================== UTILS ====================
def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def draw_camera_name(img, cam_name):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 3
    x, y = 20, 60
    cv2.putText(img, cam_name, (x + 2, y + 2), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, cam_name, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return img

def create_multi_view_grid(images_dict):
    GRID_COLS = 5
    GRID_ROWS = 2
    OUTPUT_WIDTH = 1920
    OUTPUT_HEIGHT = 720
    CELL_WIDTH = OUTPUT_WIDTH // GRID_COLS   # 384
    CELL_HEIGHT = OUTPUT_HEIGHT // GRID_ROWS # 360

    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    canvas[:] = (30, 30, 30)  # Dark background

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 1
    text_color = (255, 255, 255)

    for idx, cam_name in enumerate(CAMERAS):
        row = idx // GRID_COLS
        col = idx % GRID_COLS
        x_start = col * CELL_WIDTH
        y_start = row * CELL_HEIGHT

        img = images_dict.get(cam_name)
        if img is not None:
            resized = cv2.resize(img, (CELL_WIDTH, CELL_HEIGHT), interpolation=cv2.INTER_AREA)
            canvas[y_start:y_start+CELL_HEIGHT, x_start:x_start+CELL_WIDTH] = resized

        # Camera label
        cv2.putText(canvas, cam_name, (x_start + 12, y_start + 40), font, font_scale, text_color, thickness)

    return canvas

# ==================== MAIN PROJECTOR CLASS ====================
class LidarCameraProjector:
    latest_points = None
    total_points = 0
    annotations = []

    def __init__(self, sequence_folder: Path, timestamp: str, cam_name: str):
        self.sequence_folder = sequence_folder
        self.timestamp = timestamp
        self.cam_name = cam_name

        self.jpg_path = sequence_folder / "camera" / cam_name / f"{timestamp}.jpg"
        self.laz_path = sequence_folder / "lidar" / f"{timestamp}.laz"
        self.ann_path = sequence_folder / "label" / f"{timestamp}.txt"

        self.load_image_and_setup()
        self.load_lidar_once()
        self.load_annotations_once()

    def load_image_and_setup(self):
        if not self.jpg_path.exists():
            raise FileNotFoundError(f"Image not found: {self.jpg_path}")

        raw_img = cv2.imread(str(self.jpg_path))
        h, w = raw_img.shape[:2]

        cam_calib = INTRINSICS[self.cam_name]
        K = np.array(cam_calib["camera_matrix"], dtype=np.float64).reshape(3, 3)
        D_raw = np.array(cam_calib["distortion_coefficients"], dtype=np.float64).reshape(-1)
        camera_model = cam_calib.get("camera_model", "").lower()

        if self.cam_name.startswith("CAM_F") or "kannala" in camera_model or "fisheye" in camera_model:
            self.is_fisheye = True
            D = np.zeros((4, 1), dtype=np.float64)
            D[:min(4, len(D_raw)), 0] = D_raw[:4]
        elif "rational" in camera_model or len(D_raw) >= 8:
            self.is_fisheye = False
            D = np.zeros((8, 1), dtype=np.float64)
            D[:min(8, len(D_raw)), 0] = D_raw[:8]
        else:
            self.is_fisheye = False
            D = np.zeros((5, 1), dtype=np.float64)
            D[:min(5, len(D_raw)), 0] = D_raw[:5]

        Rt = np.array(EXTRINSICS[self.cam_name], dtype=np.float64)[:3, :]
        self.undistort = UNDISTORT_FISHEYE if self.is_fisheye else UNDISTORT_PINHOLE
        balance = float(np.clip(BALANCE, 0.0, 1.0))

        if self.undistort:
            # Pinhole Brown 5D / rational 8D
            K_new, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=balance)
            map1, map2 = cv2.initUndistortRectifyMap(
                K, D, np.eye(3), K_new, (w, h), cv2.CV_16SC2
            )
            self.img = cv2.remap(raw_img, map1, map2, cv2.INTER_LINEAR)
            self.K_proj = K_new
            self.D_proj = np.zeros_like(D)
        else:
            # Fisheye distorted mode
            self.img = raw_img.copy()
            self.K_proj = K.copy()
            self.D_proj = D.copy()

        self.Rt = Rt
        self.h, self.w = self.img.shape[:2]

    def load_lidar_once(self):
        if LidarCameraProjector.latest_points is None:
            if not self.laz_path.exists():
                raise FileNotFoundError(f"LiDAR file not found: {self.laz_path}")
            print(f"Loading LiDAR points from {self.timestamp}.laz ...")
            las = laspy.read(str(self.laz_path))
            LidarCameraProjector.latest_points = np.vstack((las.x, las.y, las.z)).T.astype(np.float64)
            LidarCameraProjector.total_points = len(LidarCameraProjector.latest_points)
            print(f" → {LidarCameraProjector.total_points:,} points loaded.")
        self.points = LidarCameraProjector.latest_points

    def load_annotations_once(self):
        if not LidarCameraProjector.annotations and self.ann_path.exists():
            print(f"Loading annotations from {self.timestamp}.txt ...")
            with open(self.ann_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 8: continue
                    try:
                        x, y, z, l, w, h, yaw = map(float, parts[:7])
                        class_name = ' '.join(parts[7:]).title()
                        if class_name in CLASS_COLORS:
                            LidarCameraProjector.annotations.append({
                                'x': x, 'y': y, 'z': z,
                                'l': l, 'w': w, 'h': h,
                                'yaw': yaw, 'class_name': class_name
                            })
                    except:
                        continue
            print(f" → {len(LidarCameraProjector.annotations)} annotated objects.")

    def project_points(self):
        if len(self.points) == 0:
            return self.img.copy()

        points_hom = np.hstack((self.points, np.ones((len(self.points), 1))))
        points_cam = (self.Rt @ points_hom.T).T
        mask = points_cam[:, 2] > 0.1
        points_cam = points_cam[mask]

        depths = np.linalg.norm(points_cam[:, :3], axis=1)
        bin_idx = np.clip(np.digitize(depths, DEPTH_BINS) - 1, 0, len(DEPTH_COLORS) - 1)

        pts_3d = points_cam[:, :3][:, np.newaxis, :].astype(np.float64)
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)

        if self.is_fisheye and not self.undistort:
            uv, _ = cv2.fisheye.projectPoints(pts_3d, rvec, tvec, self.K_proj, self.D_proj)
        else:
            uv, _ = cv2.projectPoints(pts_3d, rvec, tvec, self.K_proj, self.D_proj)

        uv = uv.reshape(-1, 2).round().astype(int)
        out = self.img.copy()

        valid_count = 0
        for (u, v), color in zip(uv, [DEPTH_COLORS[i] for i in bin_idx]):
            if 0 <= u < self.w and 0 <= v < self.h:
                cv2.circle(out, (u, v), 2, color, -1)
                valid_count += 1

        print(f"  {self.cam_name}: {valid_count:,}/{LidarCameraProjector.total_points:,} points projected")
        return out

    def project_boxes(self, img):
        out = img.copy()
        visible = 0
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)

        for obj in LidarCameraProjector.annotations:
            corners = np.array([
                [-obj['l']/2, -obj['w']/2, -obj['h']/2], [obj['l']/2, -obj['w']/2, -obj['h']/2],
                [obj['l']/2, obj['w']/2, -obj['h']/2], [-obj['l']/2, obj['w']/2, -obj['h']/2],
                [-obj['l']/2, -obj['w']/2, obj['h']/2], [obj['l']/2, -obj['w']/2, obj['h']/2],
                [obj['l']/2, obj['w']/2, obj['h']/2], [-obj['l']/2, obj['w']/2, obj['h']/2]
            ])
            rot = R.from_euler('z', obj['yaw']).as_matrix()
            corners = (rot @ corners.T).T + [obj['x'], obj['y'], obj['z']]
            corners_hom = np.hstack((corners, np.ones((8, 1)))).T
            corners_cam = self.Rt @ corners_hom

            if np.any(corners_cam[2, :] <= 0.1):
                continue

            pts = corners_cam[:3, :].T[:, np.newaxis].astype(np.float64)
            if self.is_fisheye and not self.undistort:
                uv, _ = cv2.fisheye.projectPoints(pts, rvec, tvec, self.K_proj, self.D_proj)
            else:
                uv, _ = cv2.projectPoints(pts, rvec, tvec, self.K_proj, self.D_proj)

            uv = uv.reshape(-1, 2).round().astype(int)
            color = CLASS_COLORS[obj['class_name']]
            edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
            for i, j in edges:
                cv2.line(out, tuple(uv[i]), tuple(uv[j]), color, 2)
            visible += 1

        return out, visible

    def process(self):
        points_img = self.project_points()
        boxes_img, visible_boxes = self.project_boxes(self.img.copy())
        combined_img, _ = self.project_boxes(points_img.copy())

        print(f"  {self.cam_name}: {visible_boxes}/{len(LidarCameraProjector.annotations)} boxes visible")

        fixed_size = (960, 960)

        # Individual saves
        for name, img in [
            ("original_image", self.img),
            ("projected_point", points_img),
            ("projected_box", boxes_img),
            ("projected_point&box", combined_img)
        ]:
            folder = RESULT_ROOT / name
            ensure_dir(folder)
            cv2.imwrite(str(folder / f"{self.cam_name}.jpg"), cv2.resize(img, fixed_size))

        # Before-after with camera name
        left = cv2.resize(self.img, fixed_size)
        left = draw_camera_name(left, self.cam_name)
        right = cv2.resize(combined_img, fixed_size)
        preview = np.hstack((left, right))

        preview_dir = RESULT_ROOT / "before_after"
        ensure_dir(preview_dir)
        cv2.imwrite(str(preview_dir / f"{self.cam_name}.jpg"), preview)

        return {
            "original": self.img,
            "points": points_img,
            "boxes": boxes_img,
            "combined": combined_img,
            "preview": preview
        }

# ==================== BEV ====================
def create_bev():
    points = LidarCameraProjector.latest_points
    annotations = LidarCameraProjector.annotations
    if points is None or len(points) == 0:
        print("No LiDAR points for BEV.")
        return

    grid_size = 0.05
    x_min, x_max = points[:, 0].min() - 10, points[:, 0].max() + 10
    y_min, y_max = points[:, 1].min() - 10, points[:, 1].max() + 10
    cols = int(np.ceil((x_max - x_min) / grid_size))
    rows = int(np.ceil((y_max - y_min) / grid_size))

    bev = np.zeros((rows, cols, 3), dtype=np.uint8)
    col_idx = ((points[:, 0] - x_min) / grid_size).astype(int)
    row_idx = ((y_max - points[:, 1]) / grid_size).astype(int)
    valid = (col_idx >= 0) & (col_idx < cols) & (row_idx >= 0) & (row_idx < rows)
    bev[row_idx[valid], col_idx[valid]] = [255, 255, 255]

    for obj in annotations:
        color = CLASS_COLORS[obj['class_name']]
        cx, cy = obj['x'], obj['y']
        l, w, yaw = obj['l'], obj['w'], obj['yaw']

        corners = np.array([[-l/2, -w/2], [l/2, -w/2], [l/2, w/2], [-l/2, w/2]])
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        corners = corners @ rot.T + [cx, cy]
        pts = np.array([[int((x - x_min)/grid_size), int((y_max - y)/grid_size)] for x, y in corners], np.int32)
        cv2.polylines(bev, [pts], True, color, thickness=3)

        # Direction arrow
        tip_x = cx + np.cos(yaw) * (l / 2 + 1.5)
        tip_y = cy + np.sin(yaw) * (l / 2 + 1.5)
        cv2.arrowedLine(bev,
                        (int((cx - x_min)/grid_size), int((y_max - cy)/grid_size)),
                        (int((tip_x - x_min)/grid_size), int((y_max - tip_y)/grid_size)),
                        color, thickness=2, tipLength=0.2)

    cv2.imwrite(str(RESULT_ROOT / f"lidar_bev_{grid_size:.3f}_horizontal.png"), bev)
    cv2.imwrite(str(RESULT_ROOT / f"lidar_bev_{grid_size:.3f}_vertical.png"), cv2.rotate(bev, cv2.ROTATE_90_COUNTERCLOCKWISE))
    print("BEV images saved.")

# ==================== MAIN ====================
def main():
    LidarCameraProjector.latest_points = None
    LidarCameraProjector.annotations = []

    print(f"\nProcessing timestamp: {TIMESTAMP}")
    print(f"Output folder: {RESULT_ROOT}")
    print("="*80)

    originals = {}
    points_dict = {}
    boxes_dict = {}
    combined_dict = {}
    previews = []

    for cam_name in CAMERAS:
        try:
            projector = LidarCameraProjector(SEQUENCE_FOLDER, TIMESTAMP, cam_name)
            result = projector.process()

            originals[cam_name] = result["original"]
            points_dict[cam_name] = result["points"]
            boxes_dict[cam_name] = result["boxes"]
            combined_dict[cam_name] = result["combined"]
            previews.append(result["preview"])
        except Exception as e:
            print(f"ERROR {cam_name}: {e}")
            blank = np.zeros((1080, 1920, 3), np.uint8)
            blank_preview = np.zeros((960, 1920, 3), np.uint8)
            for d in [originals, points_dict, boxes_dict, combined_dict]:
                d[cam_name] = blank
            previews.append(blank_preview)

    # Save multi-view grids
    cv2.imwrite(str(RESULT_ROOT / "original_image_grid.jpg"), create_multi_view_grid(originals))
    cv2.imwrite(str(RESULT_ROOT / "projected_point_grid.jpg"), create_multi_view_grid(points_dict))
    cv2.imwrite(str(RESULT_ROOT / "projected_box_grid.jpg"), create_multi_view_grid(boxes_dict))
    cv2.imwrite(str(RESULT_ROOT / "projected_point&box_grid.jpg"), create_multi_view_grid(combined_dict))

    # Before-after big grid (2 rows × 5 cols)
    before_after_big = np.vstack([np.hstack(previews[:5]), np.hstack(previews[5:])])
    cv2.imwrite(str(RESULT_ROOT / "before_and_after.jpg"), before_after_big)

    # BEV
    create_bev()

    print("\nAll visualizations completed!")
    print(f"Results saved to:\n{RESULT_ROOT}")

if __name__ == "__main__":
    main()
