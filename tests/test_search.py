import unittest

import numpy as np

from drivesearch.search import OTHER_WEATHER, SUN_REFERENCE, cosine, merge, sunny_scores, wants_sunshine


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

    def test_sunshine_filter_rejects_competing_weather_and_weak_frames(self):
        sunshine = [1, 0, 0]
        rain = [0, 1, 0]
        context = [0, 0, 1]
        prompts = np.array([sunshine] * len(SUN_REFERENCE) + [rain] * len(OTHER_WEATHER) + [context])
        frames = np.array([[0.8, 0, 0.6], [0.6, 0.8, 0], [0.01, -1, 0]], dtype=np.float16)
        narrow = sunny_scores(frames, prompts[:-1], sunny_only=True)
        detailed = sunny_scores(frames, prompts, sunny_only=False)
        self.assertAlmostEqual(narrow[0], 0.8, places=3)
        self.assertAlmostEqual(detailed[0], 0.6, places=3)
        self.assertTrue(np.isneginf(narrow[1:]).all())
        self.assertTrue(np.isneginf(detailed[1:]).all())

    def test_sunshine_filter_requires_positive_weather_intent(self):
        for query in ("Sunny", "clear skies", "a sunny road with a cyclist", "sunshine after rain"):
            self.assertTrue(wants_sunshine(query), query)
        for query in ("not sunny", "cloudy or sunny", "sunny or overcast", "rain", "clear road"):
            self.assertFalse(wants_sunshine(query), query)
