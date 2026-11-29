import os

import onnxruntime
import torch


INPUT_NAMES = ("images", "timestep")
OUTPUT_NAME = "noise"


class OnnxDiffusionModel:
  """A `BaseDiffusionModel` stand-in running the UNet with ONNX Runtime."""

  def __init__(self, path: str, diffuser) -> None:
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = (
      onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    options.inter_op_num_threads = 1
    # By default ONNX Runtime ignores the process CPU affinity.
    options.intra_op_num_threads = len(os.sched_getaffinity(0))
    self.session = onnxruntime.InferenceSession(
      path, options, providers=["CPUExecutionProvider"]
    )
    self.diffuser = diffuser

  def __call__(
    self,
    images: torch.Tensor,
    timestep: torch.Tensor,
    labels: torch.Tensor | None = None,
  ) -> torch.Tensor:
    (noise,) = self.session.run(
      [OUTPUT_NAME],
      {INPUT_NAMES[0]: images.numpy(), INPUT_NAMES[1]: timestep.numpy()},
    )
    return torch.from_numpy(noise)

  def to(self, device: str = "cpu") -> "OnnxDiffusionModel":
    if device != "cpu":
      raise ValueError("ONNX Runtime is only set up to run on the CPU here.")
    return self

  def eval(self) -> "OnnxDiffusionModel":
    return self
