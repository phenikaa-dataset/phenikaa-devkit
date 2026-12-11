# PHENIKAA OPEN DATASET

<p align="center">
  <img src="assets/introduction_box_on_lidar.gif" alt="PHENIKAA Dataset - LiDAR + 3D Boxes" width="900"/>
</p>

## About

We introduce PHENIKAA, a large-scale dataset for 3D perception and end-to-end (E2E) autonomous driving, comprising 1,500 sequences of 20 seconds each, carefully selected from over 200 hours of real-world driving data collected across diverse traffic conditions in Vietnam, Southeast Asia. PHENIKAA is designed to address critical challenges in autonomous driving research, particularly close-range interactions in densely crowded traffic environments and long-range object detection under diverse driving conditions. The dataset features a comprehensive multi-sensor configuration consisting of 10 automotive cameras and 5 LiDAR sensors, providing rich and synchronized multimodal observations. It contains 300,000 annotated frames with over 36 million 3D bounding boxes across three object categories, supporting robust 3D perception research at detection ranges of up to 250 meters. Beyond conventional 3D perception tasks, PHENIKAA also provides an end-to-end (E2E) autonomous driving benchmark, enabling systematic evaluation and comparison of learning-based driving methods.

### Sample Sequences

Multi-camera 3D box projections (5×2 grid) with ego future trajectory on `CAM_P_F`:

<p align="center">
  <img src="assets/introduction_box_on_image_01.gif" alt="PHENIKAA Sample Sequence 01 - Multi-camera 3D box projections" width="900"/>
</p>

<p align="center">
  <img src="assets/introduction_box_on_image_02.gif" alt="PHENIKAA Sample Sequence 02 - Multi-camera 3D box projections" width="900"/>
</p>

## Key Highlights

- **Largest Dataset with Rider Class**: PHENIKAA is the largest published dataset featuring the "Rider" class (motorcycles, bicycles, etc.), crucial for real-world urban driving.
- **Complete Blind-Spot Coverage**: We are the only published autonomous driving dataset with full blind-spot coverage in both camera and LiDAR domains until now.
- **Densest Annotations**: PHENIKAA is the densest autonomous driving published dataset, with more than 120 objects per frame, up to 500 objects per frame.
- **Highest 3D Box Numbers**: The entire dataset contains **36M 3D bounding boxes** — that's **3x Waymo**, **25x nuScenes**, and **450x KITTI**.

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/phenikaa-dataset/phenikaa-devkit.git
cd phenikaa-devkit

# 2. Install dependencies
python >= 3.10
pip install -r requirements.txt
```

## Download Dataset

The full PHENIKAA dataset (sequences, images, LiDAR, annotations) is available here:

[📥 Download PHENIKAA Dataset (Google Drive)](https://drive.google.com/drive/folders/1urAVZQCL5RozBYVSRkMrrM0I22PEI1t9)

## Download E2E Models

Pretrained Open-Loop E2E checkpoints (place under `OpenLoop-E2E/models/`):

[📥 Download E2E Models (Google Drive)](https://drive.google.com/drive/folders/176AYuoUKmV7HZ_wjVLLh2HLJrWMcNhXG?usp=sharing)

Available methods:

- DiffusionDrive
- DrivoR
- FPD-Drive
- SparseDrive
- TinyVAD

## Dataset Tutorials

Please move to the [📚tutorials/](https://github.com/phenikaa-dataset/phenikaa-devkit/tree/main/tutorials) folder — it contains visualization scripts ranging from simple to complex:

- Load single/multi-camera images
- Generate multi-view videos
- Inspect annotations and LiDAR points
- Project 3D boxes & LiDAR onto cameras
- Full multi-view grids + Bird's Eye View (BEV)

## License

Dataset released under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

[🔐 License: CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
