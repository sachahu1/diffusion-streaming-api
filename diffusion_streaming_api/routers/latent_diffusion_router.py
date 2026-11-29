import asyncio
import os
from collections.abc import Generator
from threading import Lock
from typing import Annotated

from diffusion_models.diffusion.diffusion_inference import DiffusionInference
from fastapi import APIRouter
from fastapi import Depends
from starlette.concurrency import iterate_in_threadpool
from starlette.responses import StreamingResponse

from diffusion_streaming_api.utils.image import image_to_bytes
from diffusion_streaming_api.utils.latent import denoise
from diffusion_streaming_api.utils.latent import load_latent_inference


latent_diffusion_router = APIRouter()

CHECKPOINT_FILE_PATH = os.environ.get(
  "LATENT_CHECKPOINT_FILE_PATH", "latent_checkpoint.pt"
)
AUTOENCODER_FILE_PATH = os.environ.get(
  "LATENT_AUTOENCODER_FILE_PATH", "latent_autoencoder.pt"
)
UNET_FILE_PATH = os.environ.get("LATENT_UNET_FILE_PATH", "latent_unet.onnx")

# Fixed, as the diffuser is shared by all requests.
NUMBER_OF_STEPS = 200
ETA = 1.0
NUMBER_OF_PREVIEWS = 10


_inference: DiffusionInference | None = None
_inference_lock = Lock()


def get_inference() -> DiffusionInference:
  """Load the model once per container."""
  global _inference
  with _inference_lock:
    if _inference is None:
      _inference = load_latent_inference(
        CHECKPOINT_FILE_PATH,
        AUTOENCODER_FILE_PATH,
        UNET_FILE_PATH,
        number_of_steps=NUMBER_OF_STEPS,
        eta=ETA,
      )
  return _inference


async def get_generator() -> Generator:
  inference = await asyncio.to_thread(get_inference)
  return denoise(inference, NUMBER_OF_PREVIEWS)


@latent_diffusion_router.get("/newImage")
async def generate_new_image(
  generator: Annotated[Generator, Depends(get_generator)],
):
  """Stream the denoising of an image as JPEG previews."""

  async def image_to_io():
    async for image in iterate_in_threadpool(generator):
      yield image_to_bytes(image)

  return StreamingResponse(
    content=image_to_io(), media_type="application/json"
  )
