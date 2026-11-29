"""The conditioning arguments of the conditional latent diffusion route."""

from collections.abc import Sequence

import torch
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field


def _attribute(name: str):
  """An optional CelebA attribute."""
  description = name.replace("_", " ")
  return Field(
    default=None,
    description=f"{description}: true to ask for it, false to exclude it.",
    json_schema_extra={"celeba_name": name},
  )


class ConditioningParameters(BaseModel):
  """Face attributes: true to include, false to exclude, omit to leave free."""

  model_config = ConfigDict(extra="forbid")

  guidance_scale: float = Field(
    default=2.0,
    ge=1.0,
    le=10.0,
    description=(
      "How closely to follow the attributes. 1 disables guidance (and halves "
      "the generation time); higher values trade variety for fidelity."
    ),
  )

  five_o_clock_shadow: bool | None = _attribute("5_o_Clock_Shadow")
  arched_eyebrows: bool | None = _attribute("Arched_Eyebrows")
  attractive: bool | None = _attribute("Attractive")
  bags_under_eyes: bool | None = _attribute("Bags_Under_Eyes")
  bald: bool | None = _attribute("Bald")
  bangs: bool | None = _attribute("Bangs")
  big_lips: bool | None = _attribute("Big_Lips")
  big_nose: bool | None = _attribute("Big_Nose")
  black_hair: bool | None = _attribute("Black_Hair")
  blond_hair: bool | None = _attribute("Blond_Hair")
  blurry: bool | None = _attribute("Blurry")
  brown_hair: bool | None = _attribute("Brown_Hair")
  bushy_eyebrows: bool | None = _attribute("Bushy_Eyebrows")
  chubby: bool | None = _attribute("Chubby")
  double_chin: bool | None = _attribute("Double_Chin")
  eyeglasses: bool | None = _attribute("Eyeglasses")
  goatee: bool | None = _attribute("Goatee")
  gray_hair: bool | None = _attribute("Gray_Hair")
  heavy_makeup: bool | None = _attribute("Heavy_Makeup")
  high_cheekbones: bool | None = _attribute("High_Cheekbones")
  male: bool | None = _attribute("Male")
  mouth_slightly_open: bool | None = _attribute("Mouth_Slightly_Open")
  mustache: bool | None = _attribute("Mustache")
  narrow_eyes: bool | None = _attribute("Narrow_Eyes")
  no_beard: bool | None = _attribute("No_Beard")
  oval_face: bool | None = _attribute("Oval_Face")
  pale_skin: bool | None = _attribute("Pale_Skin")
  pointy_nose: bool | None = _attribute("Pointy_Nose")
  receding_hairline: bool | None = _attribute("Receding_Hairline")
  rosy_cheeks: bool | None = _attribute("Rosy_Cheeks")
  sideburns: bool | None = _attribute("Sideburns")
  smiling: bool | None = _attribute("Smiling")
  straight_hair: bool | None = _attribute("Straight_Hair")
  wavy_hair: bool | None = _attribute("Wavy_Hair")
  wearing_earrings: bool | None = _attribute("Wearing_Earrings")
  wearing_hat: bool | None = _attribute("Wearing_Hat")
  wearing_lipstick: bool | None = _attribute("Wearing_Lipstick")
  wearing_necklace: bool | None = _attribute("Wearing_Necklace")
  wearing_necktie: bool | None = _attribute("Wearing_Necktie")
  young: bool | None = _attribute("Young")

  def to_labels(self, attributes: Sequence[str]) -> torch.Tensor:
    """The model's condition vector: `+1`, `-1` or `0` (unspecified)."""
    requested = {
      field.json_schema_extra["celeba_name"]: getattr(self, name)
      for name, field in type(self).model_fields.items()
      if field.json_schema_extra and getattr(self, name) is not None
    }
    unsupported = sorted(set(requested) - set(attributes))
    if unsupported:
      raise ValueError(f"The model is not conditioned on {unsupported}.")
    values = {True: 1.0, False: -1.0, None: 0.0}
    return torch.tensor(
      [values[requested.get(attribute)] for attribute in attributes]
    )
