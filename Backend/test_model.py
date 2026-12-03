import unittest

from Backend.model import (
    MODEL_ALGORITHMS,
    MODEL_STAGES,
    build_feature_values,
    predict_blue_win_probability,
    train_models,
)


class MatchOutcomeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = train_models()

    def test_trains_pre_match_and_both_snapshot_models(self) -> None:
        self.assertEqual(set(self.models), set(MODEL_STAGES))
        minimum_2026_match_counts = {
            "pre_match": 9724,
            "10": 9550,
            "15": 9551,
        }
        for stage, stage_models in self.models.items():
            self.assertEqual(set(stage_models), set(MODEL_ALGORITHMS))
            for model in stage_models.values():
                self.assertGreater(model.training_matches, 0)
                self.assertGreater(model.test_matches, 0)
                self.assertGreater(
                    model.training_matches + model.test_matches,
                    minimum_2026_match_counts[stage],
                )

    def test_draft_only_prediction_uses_picks_and_bans(self) -> None:
        features = build_feature_values(
            ["Aatrox", "Ahri", "Braum", "Caitlyn", "Diana"],
            ["Ashe", "Brand", "Camille", "Darius", "Ekko"],
            ["Fiora", "Garen", "Hecarim", "Irelia", "Jinx"],
            ["Kennen", "Leona", "Lulu", "Malphite", "Nami"],
        )
        for algorithm in MODEL_ALGORITHMS:
            probability = predict_blue_win_probability(
                self.models["pre_match"][algorithm], features
            )
            self.assertGreaterEqual(probability, 0.0)
            self.assertLessEqual(probability, 1.0)

    def test_in_game_predictions_add_snapshot_stats_at_both_minutes(self) -> None:
        features = build_feature_values(
            ["Aatrox", "Ahri", "Braum", "Caitlyn", "Diana"],
            ["Ashe", "Brand", "Camille", "Darius", "Ekko"],
            ["Fiora", "Garen", "Hecarim", "Irelia", "Jinx"],
            ["Kennen", "Leona", "Lulu", "Malphite", "Nami"],
            {"kills": 10, "deaths": 2, "assists": 20, "gold": 20000, "xp": 30000, "cs": 150},
            {"kills": 2, "deaths": 10, "assists": 4, "gold": 18000, "xp": 27000, "cs": 130},
            "blue",
        )
        for stage in ("10", "15"):
            for algorithm in MODEL_ALGORITHMS:
                probability = predict_blue_win_probability(
                    self.models[stage][algorithm], features
                )
                self.assertGreaterEqual(probability, 0.0)
                self.assertLessEqual(probability, 1.0)


if __name__ == "__main__":
    unittest.main()
