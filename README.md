# PHENIKAA OPEN DATASET

<p align="center">
  <img src="assets/introduction_box_on_lidar.gif" alt="PHENIKAA Dataset - LiDAR + 3D Boxes" width="900"/>
</p>

## About

PHENIKAA is a large-scale, complex 3D perception dataset for autonomous driving. This dataset comprises 1500 sequences, each spanning 20 seconds and carefully selected from over 200 hours of driving data collected in Vietnam's heavy traffic environments. It specifically addresses perception challenges across both close-range crowded scenes and long-range detection, while also tackling the critical sensor coverage problem in crowded, object-dense scenarios, by incorporating **10 automotive cameras (4 blind-spot, 6 long-range)** and **5 LiDAR sensors (4 blind-spot, 1 long-range)**, covering objects at distances up to **250 meters**.

### Sample Sequence

Watch a sample sequence from the dataset:

<p align="center">
  <img src="assets/introduction_box_on_image.gif" alt="PHENIKAA Sample Sequence - Camera View with Projections" width="900"/>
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

