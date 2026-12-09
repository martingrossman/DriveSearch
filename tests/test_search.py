import unittest

import numpy as np

from drivesearch.search import cosine, merge
from drivesearch.weather import REFERENCES, RULES, weather_intent, weather_prompts, weather_scores


class SearchTest(unittest.TestCase):
    def test_exact_cosine_uses_float32_and_accounts_for_quantization(self):
        vectors = np.array([[0.7, 0.1], [0.7, -0.1], [-0.3, 0.05], [0, 0]], dtype=np.float16)
        query = np.array([3, 4], dtype=np.float32)
        result = cosine(vectors, query)
        expected = np.array([
            float(np.dot(row.astype(float), query)) / (np.linalg.norm(row.astype(float)) * 5)
            if np.any(row) else 0
            for row in vectors
        ])
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, expected, atol=1e-7)

    def test_adjacent_frames_merge_and_track_the_peak(self):
        scores = np.array([.22, .40, .80, .20, .70, .56, .90])
        timestamps = [0, 1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000, 8_000_000]
        self.assertEqual(list(merge(scores, timestamps, 1, .30)), [(1, 2, 2), (4, 5, 4), (6, 6, 6)])
        self.assertEqual(list(merge(scores, timestamps, 1, .99)), [])

    def test_weather_filters_reject_competing_conditions_and_weak_frames(self):
        for condition, rule in RULES.items():
            with self.subTest(condition=condition):
                references = weather_prompts(condition)
                num_positives = len(REFERENCES[condition])
                scores = np.full((4, len(references) + 1), -0.02, dtype=np.float32)
                scores[:, 0] = [0.16, 0.17, rule.minimum - .01, 0.16]
                scores[:, num_positives] = [0.10, 0.18, -0.07, 0.16 - rule.margin / 2]
                scores[:, -1] = [0.12, 0.30, 0.30, 0.30]
                standalone = weather_scores(scores[:, :-1], condition, standalone=True)
                detailed = weather_scores(scores, condition, standalone=False)
                self.assertAlmostEqual(standalone[0], 0.16)
                self.assertAlmostEqual(detailed[0], 0.12)
                self.assertTrue(np.isneginf(standalone[1:]).all())
                self.assertTrue(np.isneginf(detailed[1:]).all())

    def test_weather_intent_distinguishes_conditions_and_context(self):
        for query, expected in {
            "Clear?": ("clear", True),
            "clear skies": ("clear", True),
            "Sunny": ("sunny", True),
            "Sun?": ("sunny", True),
            "the sun": ("sunny", True),
            "sunlight": ("sunny", True),
            "sunshine": ("sunny", True),
            "direct sunlight": ("sunny", True),
            "truck in the sun": ("sunny", False),
            "suyyn": ("sunny", True),
            "foggy": ("fog", True),
            "snow": ("snow", True),
            "rain": ("rain", True),
            "foggy road with cars": ("fog", False),
            "sunny road with no rain": ("sunny", False),
            "cars in heavy snowfall": ("snow", False),
            "rain through the windshield": ("rain", False),
        }.items():
            self.assertEqual(weather_intent(query), expected, query)
        for query in ("not sunny", "cloudy or sunny", "sunny or overcast", "snow or rain", "fog lights",
                      "clear road", "without the sun", "sun or fog", "sun visor", "sun-roof", "sunset",
                      "oncoming headlights"):
            self.assertEqual(weather_intent(query), (None, False), query)

    def test_sun_rejects_fog_and_artificial_glare(self):
        condition, standalone = weather_intent("sun")
        prompts = weather_prompts(condition)
        scores = np.full((3, len(prompts)), .08, dtype=np.float32)
        scores[:, 0] = .14
        scores[1, prompts.index(REFERENCES["fog"][0])] = .16
        scores[2, prompts.index(REFERENCES["artificial_glare"][0])] = .15
        ranked = weather_scores(scores, condition, standalone)
        self.assertAlmostEqual(ranked[0], .14)
        self.assertTrue(np.isneginf(ranked[1:]).all())

    def test_query_labels_extracts_vocabulary(self):
        from drivesearch.search import query_labels
        self.assertEqual(query_labels("pedestrian in rain"), ["pedestrian"])
        self.assertEqual(query_labels("A pedestrian crossing the street"), ["pedestrian"])
        self.assertEqual(query_labels("cars in heavy snowfall"), ["car"])
        self.assertEqual(query_labels("truck and bicycle"), ["truck", "bicycle"])
        self.assertEqual(query_labels("Wet pavement and rain while driving"), [])

    def test_query_labels_use_stored_names_and_prefer_longer_labels(self):
        from drivesearch.search import query_labels
        # The detector saves YOLO's person class as pedestrian.
        self.assertEqual(query_labels("person crossing the road"), ["pedestrian"])
        self.assertEqual(query_labels("people walking in the rain"), ["pedestrian"])
        # A police car or fire truck must not also require a separate car or truck box.
        self.assertEqual(query_labels("police car at night"), ["police car"])
        self.assertEqual(query_labels("Fire trucks in fog"), ["fire truck"])
        self.assertEqual(query_labels("a police car next to a car"), ["car", "police car"])
        self.assertEqual(query_labels("traffic lights and a stop sign"), ["traffic light", "stop sign"])
        # Detector prompt classes saved as car.
        self.assertEqual(query_labels("oncoming car with headlights"), ["car"])
        self.assertEqual(query_labels("vehicles in fog"), ["car"])

    def test_search_clip_only_flags(self):
        from unittest.mock import Mock
        from drivesearch.search import search
        store = Mock()
        store.rows.return_value = {}

        result = search(store, None, "foggy car", clip_only=True)
        self.assertTrue(result["clip_only"])

        result_prefix = search(store, None, "clip: foggy car")
        self.assertTrue(result_prefix["clip_only"])

        result_siglip = search(store, None, "siglip: foggy car")
        self.assertTrue(result_siglip["clip_only"])

        result_std = search(store, None, "foggy car")
        self.assertFalse(result_std["clip_only"])
