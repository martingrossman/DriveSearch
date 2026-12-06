import unittest

import numpy as np

from drivesearch.encounters import BODY, HEAD, TAIL, encounter_frames
from drivesearch.search import encounter_ranges


class EncounterTest(unittest.TestCase):
    def test_headlights_link_to_incoming_car_but_not_to_exiting_car(self):
        exiting = (0., .4, .126, .78)
        incoming = (.187, .40, .314, .717)
        rows = [
            (0, 0, "car", *exiting),
            (1, 100000, "headlight", .239, .566, .302, .572),
            (2, 200000, "car", *incoming),
            (2, 200000, "headlight", .212, .590, .285, .597),
            (2, 200000, "taillight", .60, .51, .62, .51),
            (3, 300000, "car", *incoming),
            (8, 800000, "car", *incoming),
        ]
        members = list(encounter_frames(rows, 10))
        self.assertEqual(members, [(1, 0, BODY), (2, 1, HEAD), (2, 2, BODY | HEAD),
                                   (3, 2, TAIL), (2, 3, BODY), (4, 8, BODY)])
        scores = np.linspace(.1, .9, 9)
        results = list(encounter_ranges(sorted(members), scores, .1, 0))
        self.assertIn((1, 3, 3, "vehicle_encounter", 2, BODY | HEAD), results)
        self.assertIn((2, 2, 2, "likely_vehicle", 3, TAIL), results)
        tails = list(encounter_ranges(sorted(members), scores, .1, TAIL))
        self.assertEqual(tails, [(2, 2, 2, "likely_vehicle", 3, TAIL)])

    def test_rejected_frame_splits_result(self):
        members = [(1, 0, HEAD), (1, 1, HEAD), (1, 2, BODY)]
        hits = list(encounter_ranges(members, np.array([.8, -.1, .6]), .1, 0))
        self.assertEqual([(h[0], h[1], h[-1]) for h in hits], [(0, 0, HEAD), (2, 2, BODY)])
