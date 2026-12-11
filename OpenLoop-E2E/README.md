# OpenLoop-E2E

5 open-loop E2E planners on Phenikaa (past **2s** → future **5s** @ **2Hz**).

```
methods/          # real folders (not symlinks): copy-safe
  DiffusionDrive  DrivoR  FPD-Drive  SparseDrive  TinyVAD
models/           # same 5 names → base + ft12e
scripts/          # train_all.sh  smoke_test.sh  eval_*.sh
env/              # conda OPC
```

## Models

| Method | Base | Fine-tuned 12e |
|--------|------|----------------|
| SparseDrive | `models/SparseDrive/base.pth` | `models/SparseDrive/ft12e.pth` |
| DiffusionDrive | `models/DiffusionDrive/base.pth` | `models/DiffusionDrive/ft12e.pth` |
| TinyVAD | `models/TinyVAD/base.pth` | `models/TinyVAD/ft12e.pth` |
| FPD-Drive | `models/FPD-Drive/base.pt` | `models/FPD-Drive/ft12e.pth` |
| DrivoR | `models/DrivoR/base.pth` | `models/DrivoR/ft12e.pth` |

Put your own weights in `models/<Method>/` with those filenames (or keep the packaged ones).

## Setup (once)

```bash
cd OpenLoop-E2E
source env/setup_env.sh          # conda env OPC
source scripts/_env.sh

# point to YOUR data (not shipped in this repo)
export OPENLOOP_DATA=/path/to/sequences
export OPENLOOP_SPLIT=/path/to/DATA_SPLIT          # Train.txt Val.txt Test.txt
export OPENLOOP_INFO=/path/to/infos_p2f5_2hz       # or build below
export OPENLOOP_CALIB=/path/to/Camera_Intrinsics.json   # local path; not shipped in this repo
```

Build infos if needed:

```bash
python -m phenikaa_devkit.build_sparsedrive_phenikaa_infos \
  --root "$OPENLOOP_DATA" --calib "$OPENLOOP_CALIB" \
  --split-dir "$OPENLOOP_SPLIT" --out-dir "$OPENLOOP_INFO" \
  --past-s 2 --future-s 5 --traj-hz 2 --stride-s 0.5
```

## Train (fine-tune from `models/*/base.*`)

All 5:

```bash
source scripts/_env.sh
bash scripts/train_all.sh
```

One method (example SparseDrive):

```bash
source scripts/_env.sh
python -m phenikaa_devkit.train_sparsedrive_ft \
  --epochs 12 --batch-size 8 --gpus 1 \
  --info-dir "$OPENLOOP_INFO" \
  --work-dir outputs/sparsedrive_ft \
  --load-from models/SparseDrive/base.pth
```

Same pattern:

- `train_diffusiondrive_ft` ← `models/DiffusionDrive/base.pth`
- `train_vad_ft` ← `models/TinyVAD/base.pth`
- `train_fpd_ft` ← `models/FPD-Drive/base.pt`
- `train_drivor_ft` ← `models/DrivoR/base.pth`

## Val / test (run `models/*/ft12e.*` or base)

Smoke (first N Test sequences, base+ft):

```bash
bash scripts/smoke_test.sh 2
```

12 curated scenarios:

```bash
bash scripts/eval_scenario12.sh
```

Full Test split:

```bash
bash scripts/eval_test.sh
# or: bash scripts/eval_test.sh --max-sequences 2
```

Eval uses checkpoints under `models/<Method>/ft12e.*` (and base) automatically when present.

## Metrics

ADE / FDE / Collision (%) at 1–5 s. Results write under `outputs/` (local only).
