from omegaconf import DictConfig
from omegaconf import OmegaConf


# Module paths of older checkpoints, longest prefixes first.
_LEGACY_TARGETS = (
  (
    "diffusion_models.gaussian_diffusion.",
    "diffusion_models.diffusion.diffusers.",
  ),
  ("diffusion_models.models.", "diffusion_models.diffusion.models."),
  ("diffusion_models.utils.schemas.", "diffusion_models.core.schemas."),
)


def load_config(config_yaml: str | None) -> DictConfig:
  """Rebuild the training config embedded in a checkpoint."""
  if config_yaml is None:
    raise ValueError(
      "The checkpoint has no embedded config, so the model cannot be rebuilt."
    )
  for legacy, current in _LEGACY_TARGETS:
    config_yaml = config_yaml.replace(legacy, current)
  return OmegaConf.create(config_yaml)
