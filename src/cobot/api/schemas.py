"""Request and response models of the prediction API."""

from pydantic import BaseModel, Field, create_model

from cobot.data import SENSORS

# One field per sensor column, named exactly as in the cleaned dataset (currents in A,
# temperatures in degC, speeds in rad/s), so the API cannot drift from the training data.
Reading = create_model(
    "Reading",
    __doc__="One sample of the robot's sensors.",
    **{name: (float, Field(...)) for name in SENSORS},
)

# A day of 1 Hz data is far more history than the longest feature window needs.
MAX_READINGS = 3600


class PredictRequest(BaseModel):
    readings: list[Reading] = Field(
        min_length=1,
        max_length=MAX_READINGS,
        description="Consecutive 1 Hz samples, oldest first. The last one is scored. "
        "Send at least 30 so every rolling feature has its full history.",
    )


class PredictResponse(BaseModel):
    probability: float = Field(description="Chance of a protective stop within the next 5 s.")
    alert: bool = Field(description="True when the probability reaches the model's threshold.")
    threshold: float = Field(description="Alert threshold chosen during training.")
    model_version: str = Field(description="Registered model version that produced the score.")


class HealthResponse(BaseModel):
    status: str
    model: str | None = None
    model_version: str | None = None
