import unittest

import numpy as np

from module1.observations import FULL_SIZE
from module1.reference import ReferencePoint
from module3.weak_labels import _core_labels


class WeakLabelTests(unittest.TestCase):
    def test_sums_distinct_frp_and_preserves_frozen_masks(self):
        case = dict(name="core", region="north", window=dict(row=1, col=1))
        cell = FULL_SIZE + 1
        points = {cell + j: [ReferencePoint(1., 105., utc, 1, j + 1, "N", frp)]
                  for j, (utc, frp) in enumerate(((1300, 1), (1301, 3), (1000, 10), (1000, 30), (1000, np.nan)))}
        points[cell].extend([points[cell][0], ReferencePoint(1.01, 105., 1300, 1, 1, "N", 1.5)])
        mask = lambda *values: np.array([values], dtype=bool)
        arrays = dict(native=mask(1, 1, 1, 1, 1), common=mask(1, 0, 0, 1, 1), positive=mask(1, 1, 1, 1, 1),
                      close_time=mask(1, 0, 1, 1, 1), weak=mask(1, 1, 0, 0, 0), edge=mask(1, 0, 0, 0, 1))
        def stats(method, cells, near, weak):
            return dict(positives=cells, methods={method: dict(eligible=len(cells), reference=len(cells),
                        close_time_reference=near, weak_reference=weak, edge_reference=2)})
        previous = dict(native=stats("candidate", list(range(cell, cell + 5)), 4, 2),
                        common=stats("fhs", [cell, cell + 3, cell + 4], 3, 1))
        times = np.array([[1000., 1000.], [2000., 2000.]])
        labels = _core_labels(case, arrays, points, times, 0, previous)
        self.assertEqual([r["frp_bin"] for r in labels.values()], ["(0,3)", "[3,10)", "[10,30)", ">=30", "missing"])
        self.assertEqual(labels[cell], dict(frp_mw=2.5, frp_bin="(0,3)", offset_s=-300., cloud_edge=True,
                                            region="north", common=True))
        self.assertIsNone(labels[cell + 4]["frp_mw"])
        self.assertFalse(labels[cell + 1]["common"])
        arrays["close_time"] = mask(0, 1, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "changed near-time cells"):
            _core_labels(case, arrays, points, times, 0, previous)
