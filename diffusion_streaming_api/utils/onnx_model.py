import os

import onnxruntime
import torch


INPUT_NAMES = ("images", "timestep")
LABELS_NAME = "labels"
OUTPUT_NAME = "noise"

# Lambda allocates one vCPU per 1769 MB.
LAMBDA_MB_PER_VCPU = 1769


def number_of_threads() -> int:
  """UNet threads: `ONNX_NUM_THREADS`, else the CPUs usable on this host."""
  override = os.environ.get("ONNX_NUM_THREADS")
  if override:
    return int(override)
  threads = len(os.sched_getaffinity(0))
  memory = os.environ.get("AWS_LAMBDA_FUNCTION_MEMORY_SIZE")
  if memory:
    threads = min(threads, round(int(memory) / LAMBDA_MB_PER_VCPU))
  return max(1, threads)


class OnnxDiffusionModel:
  """A `BaseDiffusionModel` stand-in running the UNet with ONNX Runtime."""

  def __init__(self, path: str, diffuser) -> None:
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = (
      onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    options.inter_op_num_threads = 1
    # By default ONNX Runtime ignores the process CPU affinity.
    options.intra_op_num_threads = number_of_threads()
    self.session = onnxruntime.InferenceSession(
      path, options, providers=["CPUExecutionProvider"]
    )
    self.is_conditional = LABELS_NAME in {
      model_input.name for model_input in self.session.get_inputs()
    }
    self.diffuser = diffuser

  def __call__(
    self,
    images: torch.Tensor,
    timestep: torch.Tensor,
    labels: torch.Tensor | None = None,
  ) -> torch.Tensor:
    inputs = {INPUT_NAMES[0]: images.numpy(), INPUT_NAMES[1]: timestep.numpy()}
    if self.is_conditional:
      if labels is None:
        raise ValueError("This UNet is conditional: pass labels.")
      inputs[LABELS_NAME] = labels.float().numpy()
    elif labels is not None:
      raise ValueError("This UNet is unconditional: it takes no labels.")
    (noise,) = self.session.run([OUTPUT_NAME], inputs)
    return torch.from_numpy(noise)

  def to(self, device: str = "cpu") -> "OnnxDiffusionModel":
    if device != "cpu":
      raise ValueError("ONNX Runtime is only set up to run on the CPU here.")
    return self

  def eval(self) -> "OnnxDiffusionModel":
    return self
