import unittest

from drivesearch.weak_vehicles import supported_boxes


class WeakVehiclesTest(unittest.TestCase):
    def test_confidence_band_deduplication_and_corroboration(self):
        body = [.1, .2, .3, .4]
        other = [.6, .2, .9, .4]

        def hit(label, score, box=body):
            return dict(label=label, confidence=score, box=box)

        proposals = [[hit("car", .19), hit("car", .18), hit("car", .20, other),
                      hit("truck", .119, other), hit("pedestrian", .19, other)],
                     [hit("car", .17), hit("truck", .12, other)], [hit("car", .13, other)]]
        strong = [[], [hit("car", .55)], []]
        pairs = [(0, 100000, "taillight", .14, .33, .26, .33)]
        rows = list(supported_boxes(proposals, strong, [0,500000,1500000], pairs, 2))
        self.assertEqual([(r[0],r[1],r[2],r[-1]) for r in rows],
                         [(0,"car",.19,"adjacent detection, taillight pair"),
                          (1,"truck",.12,""), (2,"car",.13,"")])

    def test_weak_neighbors_require_same_class_and_close_sample_times(self):
        car = dict(label="car", confidence=.13, box=[0,0,.2,.2])
        truck = dict(car, label="truck")
        rows = list(supported_boxes([[car],[car],[truck],[truck]], [[],[],[],[]],
                                    [0,500000,1000000,2000000], [], 2))
        self.assertEqual([r[-1] for r in rows], ["adjacent candidate","adjacent candidate","",""])
