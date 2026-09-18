"""
Tutorial 04: Load and print 3D annotations and ego pose from a timestamp.
Label format: x y z l w h yaw class
Ego pose format: 12 floats (KITTI 3x4 row-major, one line)

"""

from pathlib import Path
import numpy as np

# Configuration
SEQUENCE_FOLDER = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Mini Dataset/TWILIGHT ON BRIDGE")
TIMESTAMP = "1761388836-299722910"
CHECK_RANGE = 30

# Load annotations (label/<timestamp>.txt)
ann_path = SEQUENCE_FOLDER / "label" / f"{TIMESTAMP}.txt"
annotations = []

if ann_path.exists():
    with open(ann_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            x, y, z, l, w, h, yaw = map(float, parts[:7])
            class_name = ' '.join(parts[7:]).title()
            annotations.append({'class': class_name, 'x': x, 'y': y, 'z': z, 'l': l, 'w': w, 'h': h, 'yaw': yaw})

print(f"Loaded {len(annotations)} valid 3D annotations")
for ann in annotations[:CHECK_RANGE]:
    print(ann)

# Load ego pose (ego_pose/<timestamp>.txt)
pose_path = SEQUENCE_FOLDER / "ego_pose" / f"{TIMESTAMP}.txt"
if pose_path.exists():
    values = list(map(float, pose_path.read_text().strip().split()))
    if len(values) != 12:
        raise ValueError(f"Expected 12 ego_pose values, got {len(values)} in {pose_path}")
    ego_pose = np.array(values, dtype=np.float64).reshape(3, 4)
    print(f"\nEgo pose (3x4) from {pose_path.name}:")
    print(ego_pose)
else:
    print(f"\nEgo pose not found: {pose_path}")
