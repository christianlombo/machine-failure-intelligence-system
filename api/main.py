from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.predict import predict_failure, load_model


# --------------------------------------------------
# 1. API configuration
# --------------------------------------------------

app = FastAPI(
    title="Machine Failure Intelligence API",
    description=(
        "An ML-powered predictive maintenance API "
        "for identifying potential industrial machine failures."
    ),
    version="1.1.0"
)


# --------------------------------------------------
# 2. Input validation
# --------------------------------------------------

class MachineInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    Type: str = Field(
        pattern="^[LMH]$",
        description="Machine quality type: L, M or H"
    )

    air_temperature: float = Field(
        alias="Air temperature [K]",
        gt=0,
        allow_inf_nan=False
    )

    process_temperature: float = Field(
        alias="Process temperature [K]",
        gt=0,
        allow_inf_nan=False
    )

    rotational_speed: int = Field(
        alias="Rotational speed [rpm]",
        gt=0
    )

    torque: float = Field(
        alias="Torque [Nm]",
        ge=0,
        allow_inf_nan=False
    )

    tool_wear: int = Field(
        alias="Tool wear [min]",
        ge=0
    )


# --------------------------------------------------
# 3. Home endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Machine Failure Intelligence API is running",
        "version": app.version,
        "documentation": "/docs"
    }


# --------------------------------------------------
# 4. Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():

    try:
        load_model()

        return {
            "status": "healthy",
            "model_loaded": True
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "model_loaded": False
            }
        )


# --------------------------------------------------
# 5. Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(machine: MachineInput):

    try:

        machine_data = machine.model_dump(by_alias=True)

        result = predict_failure(machine_data)

        return result

    except FileNotFoundError:

        raise HTTPException(
            status_code=503,
            detail="Model file not found. Train the model first."
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during prediction."
        )