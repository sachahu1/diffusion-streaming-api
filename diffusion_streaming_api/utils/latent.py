"""Loading and sampling the latent diffusion models served by the API."""

from collections.abc import Generator

import torch
from diffusion_models.autoencoders.base import BaseAutoencoder
from diffusion_models.diffusion.diffusion_inference import DiffusionInference
from diffusion_models.diffusion.schemas import Checkpoint
from diffusion_models.latent.normalization import LatentNormalization
from hydra.utils import instantiate
from torchvision.transforms import v2

from diffusion_streaming_api.utils.checkpoint import load_config
from diffusion_streaming_api.utils.onnx_model import OnnxDiffusionModel


def load_latent_inference(
  checkpoint_path: str,
  autoencoder_path: str,
  unet_path: str,
  number_of_steps: int,
  eta: float,
) -> DiffusionInference:
  """Build a latent model, using only the metadata of its checkpoint."""
  checkpoint = Checkpoint.from_file(
    checkpoint_path, map_location="cpu", load_optimizer=False
  )
  if checkpoint.latent_scale_factor is None:
    raise ValueError(
      f"{checkpoint_path} is not a latent diffusion checkpoint."
    )
  config = load_config(checkpoint.config_yaml)
  diffuser = instantiate(config.diffuser)
  diffuser.number_of_steps = number_of_steps
  diffuser.eta = eta
  model = OnnxDiffusionModel(unet_path, diffuser)

  # The config's autoencoder path only exists on the training machine.
  autoencoder = BaseAutoencoder.load(autoencoder_path, map_location="cpu")
  autoencoder.eval()
  normalization = LatentNormalization(
    scale=checkpoint.latent_scale_factor,
    shift=checkpoint.latent_shift,
    whitening=checkpoint.latent_whitening,
  )

  def decode(samples: torch.Tensor) -> torch.Tensor:
    return autoencoder.decode(
      normalization.denormalize(samples.float())
    ).clamp(-1, 1)

  output_channels = config.get("eval_image_channels", 3)
  reverse_transforms = v2.Compose(
    [
      v2.Normalize(mean=[-1.0] * output_channels, std=[2.0] * output_channels),
      v2.Resize((config.reverse_image_size, config.reverse_image_size)),
    ]
  )

  return DiffusionInference(
    model=model,
    reverse_transforms=reverse_transforms,
    image_shape=(checkpoint.image_channels, config.image_size),
    device="cpu",
    decode=decode,
  )


@torch.no_grad()
def denoise(
  inference: DiffusionInference,
  number_of_previews: int,
  labels: torch.Tensor | None = None,
  guidance_scale: float = 1.0,
) -> Generator:
  """Like `get_generator`, but only decoding a few preview steps."""
  diffuser = inference.model.diffuser
  images = torch.randn(
    (1, inference.image_channels, inference.image_size, inference.image_size),
    device=inference.device,
  )
  conditioning = {}
  if labels is not None:
    conditioning = {
      "labels": labels.reshape(1, -1),
      "guidance_scale": guidance_scale,
    }
  steps = diffuser.steps
  decode_every = max(1, len(steps) // number_of_previews)
  for position, step in enumerate(steps, start=1):
    timestep = diffuser.get_timestep(images.shape[0], step)
    images = diffuser._denoise_step(
      images,
      model=inference.model,
      timestep=timestep,
      eta=diffuser.eta,
      **conditioning,
    )
    images = diffuser.clip(images)
    if position % decode_every == 0 or position == len(steps):
      yield inference._visualise_images(images)
