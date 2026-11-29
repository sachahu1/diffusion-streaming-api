"""Shrink a training checkpoint to what the API needs for inference.

python scripts/trim_checkpoint.py [options] <input.pt> <output.pt>
"""

import argparse
import pathlib

import torch
from omegaconf import OmegaConf


# Emptied, not removed: the checkpoint dataclasses require some of them.
_EMPTIED = {
  "optimizer_state_dict": {},
  "scaler": None,
  "discriminator_state_dict": None,
  "discriminator_optimizer_state_dict": None,
}


_LOAD_TARGET = "BaseAutoencoder.load"


def resolve_autoencoder(checkpoint: dict) -> dict:
  """Replace `BaseAutoencoder.load(path)` in the config by what it loads."""
  config = OmegaConf.create(checkpoint["config_yaml"])
  node = config.autoencoder
  while str(node.get("_target_", "")).endswith(_LOAD_TARGET):
    earlier = torch.load(
      node.checkpoint, weights_only=True, map_location="cpu", mmap=True
    )
    node = OmegaConf.create(earlier["config_yaml"]).autoencoder
  config.autoencoder = node
  return {**checkpoint, "config_yaml": OmegaConf.to_yaml(config)}


def trim(checkpoint: dict, metadata_only: bool = False) -> dict:
  trimmed = dict(checkpoint)
  for key, value in _EMPTIED.items():
    if key in trimmed:
      trimmed[key] = value
  trimmed["model_state_dict"] = {}
  if metadata_only:
    trimmed["ema_model_state_dict"] = None
  elif trimmed.get("ema_model_state_dict") is None:
    raise ValueError("No EMA weights to keep: the API loads the EMA weights.")
  return trimmed


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--metadata-only", action="store_true")
  parser.add_argument("--resolve-autoencoder", action="store_true")
  parser.add_argument("source", type=pathlib.Path)
  parser.add_argument("destination", type=pathlib.Path)
  arguments = parser.parse_args()

  checkpoint = torch.load(
    arguments.source, weights_only=True, map_location="cpu"
  )
  if arguments.resolve_autoencoder:
    checkpoint = resolve_autoencoder(checkpoint)
  torch.save(trim(checkpoint, arguments.metadata_only), arguments.destination)
  megabytes = lambda path: path.stat().st_size / 1e6  # noqa: E731
  print(  # noqa: T201
    f"{arguments.source}: {megabytes(arguments.source):.0f} MB -> "
    f"{arguments.destination}: {megabytes(arguments.destination):.0f} MB"
  )


if __name__ == "__main__":
  main()
