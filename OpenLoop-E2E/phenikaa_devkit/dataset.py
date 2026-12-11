"""Load Phenikaa mini-dataset sequences under 11_11_2026_All_Sequences."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

# AutoE2E / nuPlan canonical 6 slots -> Phenikaa CAM_P surround rig.
CAMERA_SLOT_MAP: dict[str, str] = {
    "front": "CAM_P_F",
    "front_left": "CAM_P_FL",
    "front_right": "CAM_P_FR",
    "rear_left": "CAM_P_L",
    "rear": "CAM_P_B",
    "rear_right": "CAM_P_R",
}

_TS_RE = re.compile(r"^(\d+)-(\d+)$")


def parse_ts_name(name: str) -> tuple[int, int]:
    """Parse ``sec-nsec`` stem into (sec, nsec)."""
    stem = Path(name).stem
    m = _TS_RE.match(stem)
    if not m:
        raise ValueError(f"Bad timestamp name: {name}")
    return int(m.group(1)), int(m.group(2))


def ts_to_ns(name: str) -> int:
    sec, nsec = parse_ts_name(name)
    return sec * 1_000_000_000 + nsec


def ts_to_us(name: str) -> int:
    return ts_to_ns(name) // 1000


@dataclass
class PhenikaaSequence:
    root: Path
    dataset: str
    sequence_id: str

    @property
    def path(self) -> Path:
        return self.root / self.dataset / self.sequence_id

    def frame_ids(self, modality: str = "lidar") -> list[str]:
        folder = self.path / modality
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        names = []
        for p in folder.iterdir():
            if p.suffix.lower() in {".laz", ".bin", ".pcd", ".txt", ".jpg", ".jpeg", ".png", ".json"}:
                names.append(p.stem)
        return sorted(names, key=ts_to_ns)

    def camera_path(self, cam: str, frame_id: str) -> Path:
        for ext in (".jpg", ".jpeg", ".png"):
            p = self.path / "camera" / cam / f"{frame_id}{ext}"
            if p.is_file():
                return p
        raise FileNotFoundError(self.path / "camera" / cam / frame_id)

    def ego_pose(self, frame_id: str) -> np.ndarray:
        """Return 4x4 ego pose (JSON may be 3x4 or 4x4)."""
        p = self.path / "ego_pose" / f"{frame_id}.json"
        m = np.asarray(json.loads(p.read_text()), dtype=np.float64)
        if m.shape == (3, 4):
            out = np.eye(4, dtype=np.float64)
            out[:3, :] = m
            return out
        if m.shape == (4, 4):
            return m
        raise ValueError(f"Unexpected ego_pose shape {m.shape} in {p}")

    def label_path(self, frame_id: str) -> Path:
        return self.path / "label" / f"{frame_id}.txt"

    def has_others(self) -> bool:
        d = self.path / "others"
        return d.is_dir() and any(d.iterdir())


class PhenikaaDataset:
    """Index of ``root/<dataset>/<sequence_id>/{camera,lidar,ego_pose,label,others}``."""

    def __init__(
        self,
        root: str | Path,
        calib_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.calib_dir = Path(calib_dir) if calib_dir else None
        self.datasets = sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and p.name.startswith("DATASET_")
        )
        self._intrinsics: dict | None = None
        self._extrinsics: dict | None = None

    def sequences(self, dataset: str | None = None) -> list[PhenikaaSequence]:
        out: list[PhenikaaSequence] = []
        for ds in self.datasets if dataset is None else [dataset]:
            ds_dir = self.root / ds
            if not ds_dir.is_dir():
                continue
            for seq in sorted(p.name for p in ds_dir.iterdir() if p.is_dir()):
                out.append(PhenikaaSequence(self.root, ds, seq))
        return out

    def iter_sequences(self, dataset: str | None = None) -> Iterator[PhenikaaSequence]:
        yield from self.sequences(dataset)

    def load_intrinsics(self) -> dict:
        if self._intrinsics is None:
            if self.calib_dir is None:
                raise RuntimeError("calib_dir not set")
            self._intrinsics = json.loads((self.calib_dir / "Camera_Intrinsics.json").read_text())
        return self._intrinsics

    def load_camera_to_ego(self) -> dict[str, np.ndarray]:
        """Return 4x4 camera_to_ego from Sensor_Extrinsics*.json."""
        if self._extrinsics is None:
            if self.calib_dir is None:
                raise RuntimeError("calib_dir not set")
            candidates = (
                self.calib_dir / "Sensor_Extrinsics.json",
                self.calib_dir / "Sensor_Extrinsics_Final.json",
            )
            path = next((p for p in candidates if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(
                    f"No Sensor_Extrinsics*.json under {self.calib_dir}"
                )
            raw = json.loads(path.read_text())
            self._extrinsics = {
                k: np.asarray(v, dtype=np.float64)
                for k, v in raw.items()
                if isinstance(v, list)
            }
        return self._extrinsics

    def camera_K(self, cam: str) -> tuple[np.ndarray, tuple[int, int]]:
        meta = self.load_intrinsics()[cam]
        K = np.asarray(meta["camera_matrix"], dtype=np.float64)
        wh = (int(meta["image_width"]), int(meta["image_height"]))
        return K, wh

    def summary(self) -> dict[str, int]:
        return {ds: len(self.sequences(ds)) for ds in self.datasets}
