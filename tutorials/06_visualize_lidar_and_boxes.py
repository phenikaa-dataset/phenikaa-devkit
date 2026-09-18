"""
Tutorial 06: Visualize LiDAR point cloud with 3D bounding boxes using Open3D.
Colors points with a jet colormap based on intensity.

"""

import numpy as np
import laspy
import open3d as o3d
from pathlib import Path

# Configuration
SEQUENCE_FOLDER = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Mini Dataset/TWILIGHT ON BRIDGE")
TIMESTAMP = "1761388836-299722910"

laz_path = SEQUENCE_FOLDER / "lidar" / f"{TIMESTAMP}.laz"
ann_path = SEQUENCE_FOLDER / "label" / f"{TIMESTAMP}.txt"

CLASS_COLORS = {
    "Car": [1.0, 1.0, 0.0],        # Yellow
    "Rider": [0.0, 1.0, 0.0],      # Green
    "Pedestrian": [1.0, 0.0, 0.0]  # Red
}

if not laz_path.exists():
    raise FileNotFoundError(f"LiDAR file not found: {laz_path}")

# Load point cloud
las = laspy.read(str(laz_path))
points = np.vstack((las.x, las.y, las.z)).T

if "intensity" in las.point_format.dimension_names:
    intensity = las.intensity.astype(np.float32)
else:
    intensity = np.ones(len(points), dtype=np.float32) * 128.0

intensity_norm = intensity / (intensity.max() + 1e-8)

# Jet colormap
def jet_colormap(t):
    r = np.clip(np.minimum(4 * t - 1.5, -4 * t + 4.5), 0.0, 1.0)
    g = np.clip(np.minimum(4 * t - 0.5, -4 * t + 3.5), 0.0, 1.0)
    b = np.clip(np.minimum(4 * t + 0.5, -4 * t + 2.5), 0.0, 1.0)
    return np.stack([r, g, b], axis=1)

colors = jet_colormap(intensity_norm)

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)

# Load boxes
boxes = []
if ann_path.exists():
    with open(ann_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            try:
                x, y, z, l, w, h, yaw = map(float, parts[:7])
                class_name = " ".join(parts[7:]).title()
                if class_name not in CLASS_COLORS:
                    continue

                corners = np.array([
                    [-l/2, -w/2, -h/2], [l/2, -w/2, -h/2],
                    [l/2, w/2, -h/2], [-l/2, w/2, -h/2],
                    [-l/2, -w/2, h/2], [l/2, -w/2, h/2],
                    [l/2, w/2, h/2], [-l/2, w/2, h/2]
                ])

                cos_y = np.cos(yaw)
                sin_y = np.sin(yaw)
                rot = np.array([[cos_y, -sin_y, 0.0],
                                [sin_y, cos_y, 0.0],
                                [0.0, 0.0, 1.0]])
                corners = corners @ rot.T + np.array([x, y, z])

                lines = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],
                         [0,4],[1,5],[2,6],[3,7]]

                line_set = o3d.geometry.LineSet()
                line_set.points = o3d.utility.Vector3dVector(corners)
                line_set.lines = o3d.utility.Vector2iVector(lines)
                color = CLASS_COLORS[class_name]
                line_set.colors = o3d.utility.Vector3dVector([color] * len(lines))
                boxes.append(line_set)
            except ValueError:
                continue

# Visualize
geometries = [pcd] + boxes
coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0)
geometries.append(coord_frame)

vis = o3d.visualization.Visualizer()
vis.create_window(window_name=f"PHENIKAA Dataset - {TIMESTAMP}", width=1600, height=900)

for geom in geometries:
    vis.add_geometry(geom)

opt = vis.get_render_option()
opt.point_size = 2.0
opt.background_color = np.array([0.8, 0.8, 0.8])
opt.line_width = 5.0

vis.run()
vis.destroy_window()
