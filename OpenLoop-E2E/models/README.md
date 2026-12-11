# OpenLoop-E2E Models

Download pretrained checkpoints and place them under this folder:

```text
/media/z/SSD_4T_11/Open_PhenikaaX_Dataset/Phenikaa-Devkit/OpenLoop-E2E/models
```

## Download

[📥 Download E2E Models (Google Drive)](https://drive.google.com/drive/folders/176AYuoUKmV7HZ_wjVLLh2HLJrWMcNhXG?usp=sharing)

Drive folders match the local layout: `DiffusionDrive`, `DrivoR`, `FPD-Drive`, `SparseDrive`, `TinyVAD`.

## Expected layout

```text
models/
├── DiffusionDrive/
│   ├── base.pth
│   └── ft12e.pth
├── DrivoR/
│   ├── base.pth
│   └── ft12e.pth
├── FPD-Drive/
│   ├── base.pt
│   └── ft12e.pth
├── SparseDrive/
│   ├── base.pth
│   └── ft12e.pth
└── TinyVAD/
    ├── base.pth
    └── ft12e.pth
```

## Quick setup

```bash
cd /media/z/David/Open_PhenikaaX_Dataset/Phenikaa-Devkit/OpenLoop-E2E/models

mkdir -p DiffusionDrive DrivoR FPD-Drive SparseDrive TinyVAD

# After downloading from Google Drive, copy files into the folders above.
# Example:
# cp ~/Downloads/DiffusionDrive/base.pth DiffusionDrive/
# cp ~/Downloads/DiffusionDrive/ft12e.pth DiffusionDrive/
```

Weights are not committed to git (see `.gitignore`). Keep only the folder names and this README in the repo.
