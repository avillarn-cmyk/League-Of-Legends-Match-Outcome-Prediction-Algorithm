import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MaxAbsScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAYER_DATASET_PATHS = (
    PROJECT_ROOT / "Data" / "chaincc-players-match-data-2025.csv",
    PROJECT_ROOT / "Data" / "chaincc-players-match-data-2026.csv",
)
TEAM_DATASET_PATHS = (
    PROJECT_ROOT / "Data" / "chaincc-teams-match-data-2025.csv",
    PROJECT_ROOT / "Data" / "chaincc-teams-match-data-2026.csv",
)
SNAPSHOT_MINUTES = (10, 15)
SNAPSHOT_STATS = ("kills", "deaths", "assists", "gold", "xp", "cs")
MODEL_STAGES = ("pre_match", "10", "15")
MODEL_ALGORITHMS = ("logistic_regression", "random_forest")


@dataclass(frozen=True)
class _DraftTeam:
    result: int
    picks: tuple[str, ...]
    bans: tuple[str, ...]
    first_blood: bool


@dataclass
class _PlayerTeamAggregate:
    player_count: int = 0
    snapshot_totals: dict[int, dict[str, float]] = field(
        default_factory=lambda: {
            minute: {stat: 0.0 for stat in SNAPSHOT_STATS}
            for minute in SNAPSHOT_MINUTES
        }
    )
    snapshot_valid: dict[int, bool] = field(
        default_factory=lambda: {minute: True for minute in SNAPSHOT_MINUTES}
    )


@dataclass(frozen=True)
class _TrainingData:
    features: dict[str, list[dict[str, float]]]
    labels: dict[str, np.ndarray]


@dataclass(frozen=True)
class TrainedModel:
    estimator: Pipeline
    test_accuracy: float
    training_matches: int
    test_matches: int


def _parse_boolean(value: str, column: str, row_number: int) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"Invalid boolean in column {column!r}, row {row_number}")


def _parse_number(value: str, column: str, row_number: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid number in column {column!r}, row {row_number}"
        ) from error
    if not math.isfinite(number):
        raise ValueError(f"Non-finite number in column {column!r}, row {row_number}")
    return number


def _load_draft_data(
    dataset_paths: Sequence[Path] = TEAM_DATASET_PATHS,
) -> tuple[dict[str, dict[str, _DraftTeam]], tuple[str, ...]]:
    pick_columns = tuple(f"pick{index}" for index in range(1, 6))
    ban_columns = tuple(f"ban{index}" for index in range(1, 6))
    required_columns = {
        "game_id",
        "side",
        "result",
        "firstblood",
        *pick_columns,
        *ban_columns,
    }
    games: dict[str, dict[str, _DraftTeam]] = {}
    champion_names: set[str] = set()

    for dataset_path in dataset_paths:
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Team draft dataset not found: {dataset_path}")

        with dataset_path.open("r", newline="", encoding="utf-8-sig") as dataset_file:
            reader = csv.DictReader(dataset_file)
            missing_columns = required_columns.difference(reader.fieldnames or [])
            if missing_columns:
                missing = ", ".join(sorted(missing_columns))
                raise ValueError(f"Team dataset is missing required columns: {missing}")

            for row_number, row in enumerate(reader, start=2):
                game_id = (row.get("game_id") or "").strip()
                side = (row.get("side") or "").strip().lower()
                if not game_id or side not in {"blue", "red"}:
                    raise ValueError(f"Invalid game ID or side on row {row_number}")

                picks = tuple((row[column] or "").strip() for column in pick_columns)
                bans = tuple((row[column] or "").strip() for column in ban_columns)
                champion_names.update(name for name in picks + bans if name)
                team = _DraftTeam(
                    result=int(_parse_boolean(row["result"], "result", row_number)),
                    picks=picks,
                    bans=bans,
                    first_blood=_parse_boolean(
                        row["firstblood"], "firstblood", row_number
                    ),
                )
                sides = games.setdefault(game_id, {})
                if side in sides:
                    raise ValueError(f"Duplicate {side} team row in match {game_id}")
                sides[side] = team

    for game_id, sides in games.items():
        if set(sides) != {"blue", "red"}:
            raise ValueError(f"Match {game_id} must have one row per side")
        if sides["blue"].result == sides["red"].result:
            raise ValueError(f"Conflicting side results in match {game_id}")

    return games, tuple(sorted(champion_names, key=str.casefold))


def load_champion_options(
    dataset_paths: Sequence[Path] = TEAM_DATASET_PATHS,
) -> tuple[str, ...]:
    _, champion_names = _load_draft_data(dataset_paths)
    return champion_names


def build_feature_values(
    blue_picks: Sequence[str],
    blue_bans: Sequence[str],
    red_picks: Sequence[str],
    red_bans: Sequence[str],
    blue_stats: Mapping[str, float] | None = None,
    red_stats: Mapping[str, float] | None = None,
    first_blood_side: str = "none",
) -> dict[str, float]:
    features: dict[str, float] = {}
    for side, kind, champions in (
        ("blue", "pick", blue_picks),
        ("blue", "ban", blue_bans),
        ("red", "pick", red_picks),
        ("red", "ban", red_bans),
    ):
        if len(champions) != 5:
            raise ValueError(f"Each side must provide exactly five {kind}s.")
        for champion in champions:
            normalized = champion.strip()
            if not normalized:
                raise ValueError(f"Every {kind} must have a selected champion.")
            features[f"{kind}:{side}:{normalized}"] = 1.0

    if (blue_stats is None) != (red_stats is None):
        raise ValueError("Both sides' snapshot stats must be provided together.")
    if blue_stats is None or red_stats is None:
        return features
    if first_blood_side not in {"blue", "red", "none"}:
        raise ValueError("First blood side must be 'blue', 'red', or 'none'.")

    for stat in SNAPSHOT_STATS:
        blue_value = float(blue_stats[stat])
        red_value = float(red_stats[stat])
        if not math.isfinite(blue_value) or not math.isfinite(red_value):
            raise ValueError("Snapshot stats must be finite numbers.")
        if blue_value < 0 or red_value < 0:
            raise ValueError("Snapshot stats cannot be negative.")
        features[f"{stat}_diff"] = blue_value - red_value

    features["firstblood_diff"] = {
        "blue": 1.0,
        "red": -1.0,
        "none": 0.0,
    }[first_blood_side]
    return features


def load_training_data() -> _TrainingData:
    draft_games, _ = _load_draft_data()
    player_games: dict[str, dict[str, _PlayerTeamAggregate]] = {}

    required_columns = {
        "game_id",
        "side",
        *(
            f"{stat}at{minute}"
            for stat in SNAPSHOT_STATS
            for minute in SNAPSHOT_MINUTES
        ),
    }
    for dataset_path in PLAYER_DATASET_PATHS:
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Player snapshot dataset not found: {dataset_path}")

        with dataset_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as dataset_file:
            reader = csv.DictReader(dataset_file)
            missing_columns = required_columns.difference(reader.fieldnames or [])
            if missing_columns:
                missing = ", ".join(sorted(missing_columns))
                raise ValueError(f"Player dataset is missing required columns: {missing}")

            for row_number, row in enumerate(reader, start=2):
                game_id = (row.get("game_id") or "").strip()
                side = (row.get("side") or "").strip().lower()
                if not game_id or side not in {"blue", "red"}:
                    raise ValueError(f"Invalid game ID or side on row {row_number}")

                teams = player_games.setdefault(
                    game_id,
                    {"blue": _PlayerTeamAggregate(), "red": _PlayerTeamAggregate()},
                )
                team = teams[side]
                team.player_count += 1
                for minute in SNAPSHOT_MINUTES:
                    values: dict[str, float] = {}
                    for stat in SNAPSHOT_STATS:
                        column = f"{stat}at{minute}"
                        raw_value = row.get(column, "")
                        if not raw_value or not raw_value.strip():
                            team.snapshot_valid[minute] = False
                            continue
                        values[stat] = _parse_number(raw_value, column, row_number)
                    if len(values) == len(SNAPSHOT_STATS):
                        for stat, value in values.items():
                            team.snapshot_totals[minute][stat] += value

    if set(player_games) != set(draft_games):
        raise ValueError("Player and team datasets contain different match IDs.")

    features: dict[str, list[dict[str, float]]] = {
        stage: [] for stage in MODEL_STAGES
    }
    labels: dict[str, list[int]] = {stage: [] for stage in MODEL_STAGES}

    for game_id, draft_sides in draft_games.items():
        blue_draft = draft_sides["blue"]
        red_draft = draft_sides["red"]
        complete_draft = all(
            len(team.picks) == 5
            and all(team.picks)
            and len(team.bans) == 5
            and all(team.bans)
            for team in (blue_draft, red_draft)
        )
        if not complete_draft:
            continue

        blue_win = blue_draft.result
        draft_features = build_feature_values(
            blue_draft.picks,
            blue_draft.bans,
            red_draft.picks,
            red_draft.bans,
        )
        features["pre_match"].append(draft_features)
        labels["pre_match"].append(blue_win)

        player_sides = player_games[game_id]
        blue_players = player_sides["blue"]
        red_players = player_sides["red"]
        if blue_players.player_count != 5 or red_players.player_count != 5:
            raise ValueError(f"Expected five player rows per side in match {game_id}")

        first_blood_side = "none"
        if blue_draft.first_blood and not red_draft.first_blood:
            first_blood_side = "blue"
        elif red_draft.first_blood and not blue_draft.first_blood:
            first_blood_side = "red"

        for minute in SNAPSHOT_MINUTES:
            if (
                not blue_players.snapshot_valid[minute]
                or not red_players.snapshot_valid[minute]
            ):
                continue
            snapshot_features = build_feature_values(
                blue_draft.picks,
                blue_draft.bans,
                red_draft.picks,
                red_draft.bans,
                blue_players.snapshot_totals[minute],
                red_players.snapshot_totals[minute],
                first_blood_side,
            )
            stage = str(minute)
            features[stage].append(snapshot_features)
            labels[stage].append(blue_win)

    return _TrainingData(
        features=features,
        labels={
            stage: np.asarray(stage_labels, dtype=int)
            for stage, stage_labels in labels.items()
        },
    )


def _new_estimator(algorithm: str) -> Pipeline:
    if algorithm == "logistic_regression":
        return make_pipeline(
            DictVectorizer(sparse=True),
            MaxAbsScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
    if algorithm == "random_forest":
        return make_pipeline(
            DictVectorizer(sparse=True),
            RandomForestClassifier(
                n_estimators=120,
                max_features="sqrt",
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            ),
        )
    raise ValueError(f"Unknown model algorithm: {algorithm}")


def train_models() -> dict[str, dict[str, TrainedModel]]:
    training_data = load_training_data()
    models: dict[str, dict[str, TrainedModel]] = {}

    for stage in MODEL_STAGES:
        features = training_data.features[stage]
        labels = training_data.labels[stage]
        class_counts = np.bincount(labels, minlength=2)
        if (
            len(labels) < 10
            or np.count_nonzero(class_counts) != 2
            or class_counts.min() < 2
        ):
            raise ValueError(
                f"The {stage} dataset needs at least 10 matches "
                "and examples of both outcomes."
            )

        train_features, test_features, train_labels, test_labels = train_test_split(
            features,
            labels,
            test_size=0.2,
            random_state=42,
            stratify=labels,
        )
        models[stage] = {}
        for algorithm in MODEL_ALGORITHMS:
            evaluation_model = _new_estimator(algorithm)
            evaluation_model.fit(train_features, train_labels)
            test_accuracy = accuracy_score(
                test_labels, evaluation_model.predict(test_features)
            )

            final_model = _new_estimator(algorithm)
            final_model.fit(features, labels)
            models[stage][algorithm] = TrainedModel(
                estimator=final_model,
                test_accuracy=float(test_accuracy),
                training_matches=len(train_labels),
                test_matches=len(test_labels),
            )

    return models


def predict_blue_win_probability(
    trained_model: TrainedModel, feature_values: Mapping[str, float]
) -> float:
    try:
        row = {name: float(value) for name, value in feature_values.items()}
    except (TypeError, ValueError) as error:
        raise ValueError("Prediction input must contain numeric feature values.") from error
    if not all(math.isfinite(value) for value in row.values()):
        raise ValueError("Prediction features must be finite numbers.")

    class_probabilities = trained_model.estimator.predict_proba([row])[0]
    for label, probability in zip(trained_model.estimator.classes_, class_probabilities):
        if int(label) == 1:
            return float(probability)
    raise ValueError("The trained model does not contain a blue-win class.")
