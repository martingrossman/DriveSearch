import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient

from drivesearch.config import MODEL_KEY
from drivesearch.search import cosine, merge
from drivesearch.store import Store
from drivesearch.web import create_app
from drivesearch.weather import REFERENCES, RULES, SEARCH_POSITIVES, weather_intent, weather_prompts, weather_scores


class SearchTest(unittest.TestCase):
    def test_browser_search_modes_and_thresholds(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "index", Path(temp) / "videos")
            shard = store.shards / "test"
            shard.mkdir()
            np.save(shard / "embeddings.npy", np.array([[.8, .6], [1., 0.]], dtype=np.float16))
            store.publish({"path": "clip.mp4", "size": 1, "modified": 1, "fps": 1,
                           "model": MODEL_KEY, "shard": "test", "duration": 2, "frame_count": 2,
                           "vector_bytes": 8, "thumbnail_bytes": 0, "proxy_bytes": 0},
                          [0, 1_000_000], [(0, "car", .9, .1, .2, .3, .4)])

            # Weather and its rivals tie on both frames. Raw text favors the second
            # frame, while only the first has a car.
            encoder = Mock()
            encoder.text.return_value = [1., 0.]
            encoder.text_batch.side_effect = lambda prompts: [
                [1., 0.] if text in ("snow", "cars in snow") else [0., 1.] for text in prompts
            ]
            with TestClient(create_app(store, encoder), base_url="http://127.0.0.1") as client:
                def query(q="snow", **options):
                    response = client.get("/api/search", params={"q": q, **options})
                    response.raise_for_status()
                    return response.json()

                self.assertEqual(query()["results"], [])
                for phrase, ordinal in (("snow", 1), ("Snow?", 1), ("cars in snow", 0)):
                    result = query(phrase, mode="auto")
                    self.assertEqual(result["ranking"], "fallback")
                    self.assertEqual([hit["ordinal"] for hit in result["results"]], [ordinal])
                self.assertEqual(query("Snow", mode="direct")["results"][0]["ordinal"], 1)
                encoder.text.assert_called_with("snow")
                self.assertEqual(query("cars in snow", mode="direct", minimum=.9)["results"], [])
                self.assertEqual(query(mode="auto", minimum=0)["results"], [])
                relaxed = query(mode="auto", weather_margin=0)
                self.assertEqual(relaxed["ranking"], "weather")
                self.assertEqual(relaxed["results"][0]["ordinal"], 0)
                self.assertEqual(query(mode="auto", weather_margin=0, weather_minimum=.7)["results"], [])
                response = client.get("/api/search", params={"q": "snow", "weather_margin": 2.01})
                self.assertEqual(response.status_code, 422)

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
                num_positives = len(SEARCH_POSITIVES[condition])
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

    def test_snow_on_verges_qualifies_with_bare_pavement(self):
        prompts = weather_prompts("snow")
        # Rounded cosine scores from a roadside-snow frame. The older snow
        # descriptions alone lose to the competing fog description.
        scores = np.full((1, len(prompts)), .10, dtype=np.float32)
        scores[0, 0] = .114
        scores[0, prompts.index(REFERENCES["fog"][0])] = .122
        scores[0, prompts.index("a winter highway with traffic on bare pavement and snow along the verges")] = .154
        self.assertAlmostEqual(weather_scores(scores, "snow", standalone=True)[0], .154)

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
