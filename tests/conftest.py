import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".cache/ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/matplotlib"))


def pytest_sessionstart(session):
    import torch

    torch.set_num_threads(2)
