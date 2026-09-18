"""
Tutorial 01: Load and display a single image from a specific camera and timestamp.

"""

import cv2
from pathlib import Path

# Configuration
SEQUENCE_FOLDER = Path("/media/z/David/Projects/Open_PhenikaaX_Dataset/Mini Dataset/TWILIGHT ON BRIDGE")
TIMESTAMP = "1761388836-299722910"
CAMERA = "CAM_P_F"  # Can be changed to any valid camera name

# Construct image path (camera/<CAM>/<timestamp>.jpg)
image_path = SEQUENCE_FOLDER / "camera" / CAMERA / f"{TIMESTAMP}.jpg"

if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")

# Load and display the image
img = cv2.imread(str(image_path))
print(f"Loaded image: {img.shape} (H, W, C)")

height, width = img.shape[:2]
display_img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

window_name = f"{CAMERA} - {TIMESTAMP}"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.imshow(window_name, display_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
