"""TensorRT 10 fixed-shape execution using PyTorch-managed CUDA buffers."""

from pathlib import Path

import numpy as np
import torch


class TensorRTBackend:
    def __init__(self, path, device="cuda:0"):
        import tensorrt as trt

        if not torch.cuda.is_available() or not device.startswith("cuda"):
            raise RuntimeError("TensorRT requires CUDA")
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError("Engine incompatible with this GPU/runtime")
        self.context = self.engine.create_execution_context()
        self.inputs = []
        self.outputs = []
        self.buffers = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(d <= 0 for d in shape):
                raise ValueError("Only fixed-shape engines are supported")
            dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(name)))).dtype
            self.buffers[name] = torch.empty(shape, dtype=dtype, device=self.device)
            self.context.set_tensor_address(name, self.buffers[name].data_ptr())
            (
                self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs
            ).append(name)
        if len(self.inputs) != 1 or len(self.outputs) != 1:
            raise ValueError("Expected one input and raw output")
        self.input_shape = tuple(self.buffers[self.inputs[0]].shape)

    def __call__(self, batch):
        if tuple(batch.shape) != self.input_shape:
            raise ValueError("Input shape does not match engine")
        torch.cuda.set_device(self.device)
        buffer = self.buffers[self.inputs[0]]
        buffer.copy_(torch.from_numpy(batch).to(self.device, dtype=buffer.dtype))
        stream = torch.cuda.current_stream(self.device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        stream.synchronize()
        return self.buffers[self.outputs[0]].float().cpu().numpy().copy()
