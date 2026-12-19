"""Running models on the Hailo-8 / Hailo-8L.

``hailo_platform`` (HailoRT) is not on PyPI: on Raspberry Pi OS it comes with ``sudo apt install hailo-all``.
"""
from __future__ import annotations

import contextlib
from typing import List, Optional

import cv2
import numpy as np

from .models import find_model

SPORTS_BALL = 32          # COCO class index


def _hailo():
    try:
        import hailo_platform
    except ImportError as e:  # pragma: no cover - depends on the machine
        raise ImportError("hailo_platform (HailoRT) is not installed. On Raspberry Pi OS: sudo apt install hailo-all; "
                          "in a virtualenv create it with --system-site-packages") from e
    return hailo_platform


class HailoRuntime:
    """One Hailo device shared by several models (round-robin scheduling). Use as a context manager."""

    def __init__(self):
        hp = _hailo()
        params = hp.VDevice.create_params()
        params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.ROUND_ROBIN
        self._stack = contextlib.ExitStack()
        self.device = self._stack.enter_context(hp.VDevice(params))

    def load(self, model: str, batch: int = 1) -> "HailoNet":
        return HailoNet(self, model, batch)

    def close(self) -> None:
        self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class HailoNet:
    """A compiled model: call it with a uint8 batch (N, H, W, 3) RGB, get its first output."""

    def __init__(self, rt: HailoRuntime, model: str, batch: int = 1):
        hp = _hailo()
        self.path = find_model(model)
        hef = hp.HEF(str(self.path))
        cfg = hp.ConfigureParams.create_from_hef(hef, interface=hp.HailoStreamInterface.PCIe)
        for name in cfg:
            cfg[name].batch_size = batch
        ng = rt.device.configure(hef, cfg)[0]
        self._pipe = rt._stack.enter_context(hp.InferVStreams(
            ng, hp.InputVStreamParams.make(ng, format_type=hp.FormatType.UINT8),
            hp.OutputVStreamParams.make(ng, format_type=hp.FormatType.FLOAT32)))
        ii, oi = hef.get_input_vstream_infos()[0], hef.get_output_vstream_infos()[0]
        self._in, self._out = ii.name, oi.name
        self.input_shape = tuple(ii.shape)            # (H, W, C)

    def __call__(self, batch: np.ndarray):
        return self._pipe.infer({self._in: batch})[self._out]


class YoloBallDetector:
    """A Model Zoo YOLO (NMS on chip) reduced to the COCO "sports ball" class.

    Calling it with a batch of square RGB images returns, per image, an (N, 5) array of
    ``y1, x1, y2, x2, score`` in 0..1 input coordinates.
    """

    def __init__(self, rt: HailoRuntime, model: str = "yolov11m", batch: int = 4):
        self.net = rt.load(model, batch)
        self.input_size = self.net.input_shape[0]
        self.name = self.net.path.stem

    def __call__(self, batch: np.ndarray) -> List[np.ndarray]:
        out = self.net(batch)
        return [np.asarray(r[SPORTS_BALL], np.float32).reshape(-1, 5) for r in out]


class DepthEstimator:
    """Rough metric depth from two models: SCDepthV3 (clean layout, relative scale) scaled by
    FastDepth's median (rough metres). The scale is smoothed over time so scene changes don't swing it."""

    def __init__(self, rt: HailoRuntime, sc_model: str = "scdepthv3", fast_model: str = "fast_depth"):
        self.sc, self.fast = rt.load(sc_model), rt.load(fast_model)
        self.k: Optional[float] = None

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """Depth map in metres (at the SCDepth model's resolution) for an RGB frame."""
        sh, sw = self.sc.input_shape[:2]
        fh, fw = self.fast.input_shape[:2]
        x = self.sc(cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)[None])[0][..., 0]
        sc = 1.0 / (10.0 / (1.0 + np.exp(-x)) + 0.01)      # SC-Depth: disparity = 10*sigmoid + 0.01
        fd = self.fast(cv2.resize(rgb, (fw, fh), interpolation=cv2.INTER_AREA)[None])[0][..., 0]
        k_now = float(np.median(fd)) / float(np.median(sc))
        self.k = k_now if self.k is None else 0.9 * self.k + 0.1 * k_now
        return sc * self.k
