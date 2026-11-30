"""Project-owned RGB-T extension of official Ultralytics YOLO11n."""

from copy import deepcopy

import torch
from torch import nn
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace


class AdaptiveFusion(nn.Module):
    """Two spatial modality weights, normalized over modality, shared across channels."""

    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2 * channels, max(8, channels // 8), 1),
            nn.SiLU(),
            nn.Conv2d(max(8, channels // 8), 2, 1),
        )

    def forward(self, rgb, ir, return_weights=False):
        weights = self.gate(torch.cat((rgb, ir), dim=1)).softmax(dim=1)
        output = rgb * weights[:, 0:1] + ir * weights[:, 1:2]
        return (output, weights) if return_weights else output


class ConcatFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, rgb, ir):
        return self.reduce(torch.cat((rgb, ir), dim=1))


class RGBTDetectionModel(DetectionModel):
    """Two independent YOLO11 backbones and one shared stock neck/detection head.

    Keep official model graph and indices, override only the feature-producing pass.
    No global parser patch or site-packages mutation. Six-channel input is [RGB|IR].
    """

    feature_indices = (4, 6, 10)

    def __init__(self, nc=1, fusion="adaptive"):
        if fusion not in ("concat", "adaptive"):
            raise ValueError("fusion must be concat or adaptive")
        super().__init__("yolo11n.yaml", ch=3, nc=nc, verbose=False)
        if len(self.model) != 24:
            raise RuntimeError("Unsupported upstream YOLO11n graph; revalidate adapter")
        self.ir_backbone = deepcopy(self.model[:11])
        if any(m.f != -1 for m in self.ir_backbone):
            raise RuntimeError("Unexpected backbone graph")
        channels = {}
        with torch.no_grad():
            x = torch.zeros(1, 3, 64, 64)
            # eval avoids changing BN running statistics while inspecting feature dimensions.
            was_training = self.training
            self.eval()
            for i, m in enumerate(self.model[:11]):
                x = m(x)
                if i in self.feature_indices:
                    channels[i] = x.shape[1]
            self.train(was_training)
        fusion_cls = AdaptiveFusion if fusion == "adaptive" else ConcatFusion
        self.fusion = nn.ModuleDict({str(i): fusion_cls(channels[i]) for i in self.feature_indices})
        self.yaml["channels"] = 6
        self.args = IterableSimpleNamespace(**DEFAULT_CFG_DICT)
        self.fusion_kind = fusion

    def _predict_once(self, x, profile=False, embed=None):
        # Base constructor performs a three-channel stride probe before custom branches exist.
        if not hasattr(self, "ir_backbone"):
            return super()._predict_once(x, profile, embed)
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError("Expected NCHW RGB|IR six-channel tensor")
        if profile or embed is not None:
            raise NotImplementedError("Use project benchmark, not stock profiling/embeddings")
        rgb, ir = x[:, :3], x[:, 3:]
        saved = []
        for i, layer in enumerate(self.model):
            if i < 11:
                rgb = layer(rgb)
                ir = self.ir_backbone[i](ir)
                result = self.fusion[str(i)](rgb, ir) if i in self.feature_indices else rgb
            else:
                if layer.f == -1:
                    inputs = result
                elif isinstance(layer.f, int):
                    inputs = saved[layer.f]
                else:
                    inputs = [result if j == -1 else saved[j] for j in layer.f]
                result = layer(inputs)
            saved.append(result)
        return result

    def load_single_modal(self, weights):
        """Copy compatible official weights, then initialize both backbone streams equally."""
        super().load(weights, verbose=False)
        self.ir_backbone.load_state_dict(self.model[:11].state_dict(), strict=True)
        return self
