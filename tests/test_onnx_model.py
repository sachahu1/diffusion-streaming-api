import pytest
import torch

from diffusion_streaming_api.utils.onnx_model import INPUT_NAMES
from diffusion_streaming_api.utils.onnx_model import LABELS_NAME
from diffusion_streaming_api.utils.onnx_model import OUTPUT_NAME
from diffusion_streaming_api.utils.onnx_model import OnnxDiffusionModel
from diffusion_streaming_api.utils.onnx_model import number_of_threads


class _TinyUnet(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)

  def forward(self, images, timestep):
    return self.conv(images) * timestep.float().reshape(-1, 1, 1, 1)


@pytest.fixture
def exported(tmp_path):
  torch.manual_seed(0)
  model = _TinyUnet().eval()
  path = tmp_path / "tiny.onnx"
  torch.onnx.export(
    model,
    (torch.randn(1, 4, 8, 8), torch.zeros(1, dtype=torch.int64)),
    str(path),
    input_names=list(INPUT_NAMES),
    output_names=[OUTPUT_NAME],
    opset_version=17,
    dynamo=False,
  )
  return model, str(path)


def test_runs_the_exported_unet_like_pytorch(exported):
  model, path = exported
  onnx_model = OnnxDiffusionModel(path, diffuser=object())
  images = torch.randn(1, 4, 8, 8)
  timestep = torch.tensor([3])
  with torch.no_grad():
    expected = model(images, timestep)
  actual = onnx_model(images, timestep)
  assert isinstance(actual, torch.Tensor)
  torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_stands_in_for_a_diffusion_model(exported):
  _, path = exported
  diffuser = object()
  onnx_model = OnnxDiffusionModel(path, diffuser)
  assert onnx_model.to("cpu").eval() is onnx_model
  assert onnx_model.diffuser is diffuser


def test_refuses_other_devices(exported):
  _, path = exported
  with pytest.raises(ValueError):
    OnnxDiffusionModel(path, object()).to("cuda")


@pytest.fixture
def four_cpus(monkeypatch):
  monkeypatch.delenv("ONNX_NUM_THREADS", raising=False)
  monkeypatch.delenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", raising=False)
  monkeypatch.setattr("os.sched_getaffinity", lambda _: {0, 1, 2, 3})


def test_threads_default_to_the_usable_cpus(four_cpus):
  assert number_of_threads() == 4


@pytest.mark.parametrize(
  ("memory", "expected"), [("1769", 1), ("3008", 2), ("5308", 3), ("10240", 4)]
)
def test_threads_follow_the_lambda_memory(
  four_cpus, monkeypatch, memory, expected
):
  monkeypatch.setenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", memory)
  assert number_of_threads() == expected


def test_threads_can_be_overridden(four_cpus, monkeypatch):
  monkeypatch.setenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", "3008")
  monkeypatch.setenv("ONNX_NUM_THREADS", "3")
  assert number_of_threads() == 3


class _TinyConditionalUnet(_TinyUnet):
  def forward(self, images, timestep, labels):
    return super().forward(images, timestep) + labels.sum(1).reshape(
      -1, 1, 1, 1
    )


def test_conditional_unet_takes_labels_for_any_batch_size(tmp_path):
  model = _TinyConditionalUnet().eval()
  path = str(tmp_path / "conditional.onnx")
  names = [*INPUT_NAMES, LABELS_NAME]
  torch.onnx.export(
    model,
    (
      torch.randn(1, 4, 8, 8),
      torch.zeros(1, dtype=torch.int64),
      torch.ones(1, 3),
    ),
    path,
    input_names=names,
    output_names=[OUTPUT_NAME],
    dynamic_axes={name: {0: "batch"} for name in [*names, OUTPUT_NAME]},
    opset_version=17,
    dynamo=False,
  )
  onnx_model = OnnxDiffusionModel(path, diffuser=object())
  inputs = (torch.randn(2, 4, 8, 8), torch.tensor([3, 4]), torch.ones(2, 3))
  with torch.no_grad():
    torch.testing.assert_close(onnx_model(*inputs), model(*inputs))
  with pytest.raises(ValueError, match="labels"):
    onnx_model(*inputs[:2])
