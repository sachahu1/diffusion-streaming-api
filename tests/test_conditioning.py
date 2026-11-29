import pytest
from diffusion_models.diffusion.conditioning import CELEBA_ATTRIBUTES
from fastapi.testclient import TestClient
from pydantic import ValidationError

from diffusion_streaming_api.api import app
from diffusion_streaming_api.routers import conditional_latent_diffusion_router
from diffusion_streaming_api.schemas.conditioning import ConditioningParameters


def test_schema_has_one_field_per_model_attribute():
  names = [
    field.json_schema_extra["celeba_name"]
    for field in ConditioningParameters.model_fields.values()
    if field.json_schema_extra
  ]
  assert names == list(CELEBA_ATTRIBUTES)


def test_labels_mark_present_absent_and_unspecified():
  labels = ConditioningParameters(
    eyeglasses=True, male=False, five_o_clock_shadow=True
  ).to_labels(CELEBA_ATTRIBUTES)
  assert labels[CELEBA_ATTRIBUTES.index("Eyeglasses")] == 1
  assert labels[CELEBA_ATTRIBUTES.index("Male")] == -1
  assert labels[CELEBA_ATTRIBUTES.index("5_o_Clock_Shadow")] == 1
  assert labels.abs().sum() == 3


def test_labels_reject_attributes_the_model_does_not_know():
  with pytest.raises(ValueError, match="Eyeglasses"):
    ConditioningParameters(eyeglasses=True).to_labels(["Male"])


@pytest.mark.parametrize(
  "arguments", [{"glasses": True}, {"guidance_scale": 0.5}]
)
def test_schema_rejects_invalid_arguments(arguments):
  with pytest.raises(ValidationError):
    ConditioningParameters(**arguments)


@pytest.mark.parametrize(
  ("query", "expected_guidance"),
  [("", 1.0), ("?eyeglasses=true&male=false&guidance_scale=3", 3.0)],
)
def test_route_passes_the_query_to_the_sampler(
  monkeypatch, query, expected_guidance
):
  calls = []

  def fake_denoise(inference, previews, labels, guidance_scale):
    calls.append((labels, guidance_scale))
    return iter(())

  router = conditional_latent_diffusion_router
  monkeypatch.setattr(router, "get_inference", lambda: None)
  monkeypatch.setattr(router, "denoise", fake_denoise)
  response = TestClient(app).get(
    f"/conditional-latent-diffusion/newImage{query}"
  )
  assert response.status_code == 200
  ((labels, guidance_scale),) = calls
  assert guidance_scale == expected_guidance
  assert labels.abs().sum() == (2 if query else 0)


@pytest.mark.parametrize("query", ["glasses=true", "guidance_scale=50"])
def test_route_rejects_invalid_queries(query):
  response = TestClient(app).get(
    f"/conditional-latent-diffusion/newImage?{query}"
  )
  assert response.status_code == 422
