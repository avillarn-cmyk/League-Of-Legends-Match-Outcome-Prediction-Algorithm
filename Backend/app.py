from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from Backend.model import (
    MODEL_ALGORITHMS,
    TrainedModel,
    build_feature_values,
    load_champion_options,
    predict_blue_win_probability,
    train_models,
)


FRONTEND_DIR = Path(__file__).resolve().parents[1] / "FrontEnd"


class DraftSide(BaseModel):
    picks: list[str] = Field(min_length=5, max_length=5)
    bans: list[str] = Field(min_length=5, max_length=5)


class MatchDraft(BaseModel):
    blue: DraftSide
    red: DraftSide


class SideStats(BaseModel):
    kills: int = Field(ge=0)
    deaths: int = Field(ge=0)
    assists: int = Field(ge=0)
    gold: float = Field(ge=0)
    xp: float = Field(ge=0)
    cs: float = Field(ge=0)


class MatchPredictionRequest(BaseModel):
    stage: Literal["pre_match", "10", "15"]
    algorithm: Literal["logistic_regression", "random_forest"] = "logistic_regression"
    draft: MatchDraft
    user_side: Literal["blue", "red"]
    blue_stats: SideStats | None = None
    red_stats: SideStats | None = None
    first_blood_side: Literal["blue", "red", "none"] = "none"


app = FastAPI(title="League Match Outcome Predictor")


@lru_cache(maxsize=1)
def get_trained_models() -> dict[str, dict[str, TrainedModel]]:
    return train_models()


@lru_cache(maxsize=1)
def get_champion_options() -> tuple[str, ...]:
    return load_champion_options()


def load_models() -> dict[str, dict[str, TrainedModel]]:
    try:
        return get_trained_models()
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def _prediction_features(request: MatchPredictionRequest) -> dict[str, float]:
    if request.stage != "pre_match" and (
        request.blue_stats is None or request.red_stats is None
    ):
        raise HTTPException(
            status_code=422,
            detail="Both teams' snapshot stats are required for an in-game prediction.",
        )

    try:
        return build_feature_values(
            request.draft.blue.picks,
            request.draft.blue.bans,
            request.draft.red.picks,
            request.draft.red.bans,
            request.blue_stats.model_dump() if request.blue_stats else None,
            request.red_stats.model_dump() if request.red_stats else None,
            request.first_blood_side,
        )
    except (KeyError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/health")
def health() -> dict[str, object]:
    models = load_models()
    return {
        "status": "ready",
        "models": {
            stage: {
                algorithm: {
                    "test_accuracy_percent": round(model.test_accuracy * 100, 1),
                    "matches": model.training_matches + model.test_matches,
                    "test_matches": model.test_matches,
                }
                for algorithm, model in stage_models.items()
            }
            for stage, stage_models in models.items()
        },
        "algorithms": list(MODEL_ALGORITHMS),
    }


@app.get("/api/options")
def options() -> dict[str, list[str]]:
    try:
        return {"champions": list(get_champion_options())}
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/predict")
def predict(request: MatchPredictionRequest) -> dict[str, float | int | str]:
    model = load_models()[request.stage][request.algorithm]
    blue_probability = predict_blue_win_probability(
        model, _prediction_features(request)
    )
    user_probability = (
        blue_probability if request.user_side == "blue" else 1 - blue_probability
    )
    predicted_winner = "blue" if blue_probability >= 0.5 else "red"

    return {
        "stage": request.stage,
        "algorithm": request.algorithm,
        "blue_win_percent": round(blue_probability * 100, 1),
        "red_win_percent": round((1 - blue_probability) * 100, 1),
        "user_side": request.user_side,
        "user_win_percent": round(user_probability * 100, 1),
        "predicted_winner": predicted_winner,
        "test_accuracy_percent": round(model.test_accuracy * 100, 1),
        "test_matches": model.test_matches,
    }


app.mount(
    "/",
    StaticFiles(directory=str(FRONTEND_DIR), html=True),
    name="frontend",
)
