#!/usr/bin/env python3
"""Fine-tune TinyVAD on Phenikaa — same CLI style as train_fpd_ft / train_drivor_ft.

Freeze: ResNet50 backbone + FPN neck
Train:  VADHead (det / agent traj / ego planning)
Data:   outputs/phenikaa_ft_p2f5_2hz/vad_infos (auto-converted from shared infos)
Cams:   6 surround
Protocol: past 2s / future 5s @ 2Hz (fut_ts=10), 12 epochs, batch=8
Loss:   plan_reg + plan_col (+ det/motion); map losses zeroed (no HD map)

Example:
  conda activate vad
  cd "/media/server-03/8TB_03/PHENIKAA DATASET"
  export PYTHONPATH="$PWD:$PWD/methods/TinyVAD:$PYTHONPATH"
  python -m phenikaa_devkit.train_vad_ft \\
    --epochs 12 --batch-size 8 --workers 8 \\
    --load-from TinyVAD/ckpts/VAD_tiny.pth
"""

from __future__ import annotations

import sys


def main() -> None:
    # inject defaults so train_vad_style_ft gets --model vad
    if "--model" not in sys.argv:
        sys.argv[1:1] = ["--model", "vad"]
    from phenikaa_devkit.train_vad_style_ft import main as _main

    _main()


if __name__ == "__main__":
    main()
