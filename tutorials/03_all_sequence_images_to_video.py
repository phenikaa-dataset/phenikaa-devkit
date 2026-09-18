"""
Tutorial 03: Create a video from all sequence images in a 5x2 multi-camera grid.
This script processes all timestamps to generate a video.

"""

import cv2
import numpy as np
from pathlib import Path
import re

# Configuration
SEQUENCE_FOLDER = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Mini Dataset/TWILIGHT ON BRIDGE")
CAMERA_ROOT = SEQUENCE_FOLDER / "camera"
RESULT_ROOT = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Phenikaa-Devkit/results")
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

sequence_name = SEQUENCE_FOLDER.name.replace(" ", "_")
OUTPUT_VIDEO = RESULT_ROOT / f"{sequence_name}_multi_camera_5x2.mp4"
FPS = 10

# Grid settings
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

# Extract timestamps
ref_folder = CAMERA_ROOT / CAMERAS[0]
timestamp_pattern = re.compile(r"(\d{10}-\d{9})\.jpg")
timestamps = sorted({match.group(1) for file in ref_folder.glob("*.jpg") if (match := timestamp_pattern.match(file.name))})

if not timestamps:
    raise ValueError("No frames found.")

print(f"Found {len(timestamps)} frames. Output: {OUTPUT_VIDEO}")

# Video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_writer = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, FPS, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

# Text settings
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.8
font_thickness = 1
text_color = (255, 255, 255)
padding_left = 12
padding_top = 40

frame_count = 0
for ts in timestamps:
    frame_count += 1
    print(f"Processing {frame_count}/{len(timestamps)} → {ts}", end="\r")

    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    canvas[:] = (30, 30, 30)  # Dark background

    for idx, camera in enumerate(CAMERAS):
        img_path = CAMERA_ROOT / camera / f"{ts}.jpg"
        row = idx // GRID_COLS
        col = idx % GRID_COLS
        x = col * CELL_WIDTH
        y = row * CELL_HEIGHT

        if img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                resized = cv2.resize(img, (CELL_WIDTH, CELL_HEIGHT), interpolation=cv2.INTER_AREA)
                canvas[y:y + CELL_HEIGHT, x:x + CELL_WIDTH] = resized
                cv2.putText(canvas, camera, (x + padding_left, y + padding_top),
                            font, font_scale, text_color, font_thickness)
        else:
            cv2.putText(canvas, camera, (x + padding_left, y + padding_top),
                        font, font_scale, (0, 0, 255), font_thickness)
            cv2.putText(canvas, "MISSING", (x + padding_left, y + padding_top + 40),
                        font, font_scale, (0, 0, 255), font_thickness)

    # Timestamp
    cv2.putText(canvas, ts, (OUTPUT_WIDTH - 500, OUTPUT_HEIGHT - 30),
                font, 0.8, (255, 255, 255), 1)

    video_writer.write(canvas)

video_writer.release()
print("\nVideo created successfully!")
