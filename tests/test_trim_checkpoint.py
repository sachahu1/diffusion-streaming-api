import importlib.util
import pathlib

import pytest
import torch
from omegaconf import OmegaConf


_SCRIPT = (
  pathlib.Path(__file__).parent.parent / "scripts" / "trim_checkpoint.py"
)
_spec = importlib.util.spec_from_file_location("trim_checkpoint", _SCRIPT)
trim_checkpoint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trim_checkpoint)

_ARCHITECTURE = {
  "_target_": "diffusion_models.autoencoders.vae.VariationalAutoencoder",
  "base_channels": 64,
}


def _loading(path):
  return {
    "_target_": "diffusion_models.autoencoders.base.BaseAutoencoder.load",
    "checkpoint": str(path),
    "use_ema": True,
  }


def _save(path, autoencoder):
  config = OmegaConf.to_yaml(OmegaConf.create({"autoencoder": autoencoder}))
  torch.save({"config_yaml": config}, path)


def test_resolve_autoencoder_follows_the_chain_to_the_architecture(tmp_path):
  vae, gan = tmp_path / "vae.pt", tmp_path / "gan.pt"
  _save(vae, _ARCHITECTURE)
  _save(gan, _loading(vae))
  checkpoint = torch.load(gan, weights_only=True)

  resolved = trim_checkpoint.resolve_autoencoder(checkpoint)

  autoencoder = OmegaConf.create(resolved["config_yaml"]).autoencoder
  assert autoencoder == _ARCHITECTURE
  assert str(tmp_path) not in resolved["config_yaml"]


def test_resolve_autoencoder_follows_several_stages(tmp_path):
  vae, gan, tuned = (
    tmp_path / name for name in ("vae.pt", "gan.pt", "tuned.pt")
  )
  _save(vae, _ARCHITECTURE)
  _save(gan, _loading(vae))
  _save(tuned, _loading(gan))

  resolved = trim_checkpoint.resolve_autoencoder(
    torch.load(tuned, weights_only=True)
  )

  assert OmegaConf.create(resolved["config_yaml"]).autoencoder == _ARCHITECTURE


def test_resolve_autoencoder_leaves_a_direct_architecture_alone(tmp_path):
  path = tmp_path / "vae.pt"
  _save(path, _ARCHITECTURE)

  resolved = trim_checkpoint.resolve_autoencoder(
    torch.load(path, weights_only=True)
  )

  assert OmegaConf.create(resolved["config_yaml"]).autoencoder == _ARCHITECTURE


def test_resolve_autoencoder_fails_loudly_when_an_earlier_stage_is_missing(
  tmp_path,
):
  gan = tmp_path / "gan.pt"
  _save(gan, _loading(tmp_path / "gone.pt"))

  with pytest.raises(FileNotFoundError):
    trim_checkpoint.resolve_autoencoder(torch.load(gan, weights_only=True))
