import unittest

from module3.strata import summarize


class FireStrataTests(unittest.TestCase):
    def test_counts_remain_paired_and_each_axis_partitions_its_support(self):
        labels = {"S-NPP_day": {"scan": {
            "1": dict(frp_bin="[3,10)", offset_s=-300, cloud_edge=True, region="north", common=True),
            "2": dict(frp_bin="[10,30)", offset_s=300.001, cloud_edge=False, region="se_asia", common=True),
            "3": dict(frp_bin="missing", offset_s=0, cloud_edge=True, region="se_asia", common=False),
        }}}
        released = dict(positive=[1, 2, 3], weak=[1], methods={"test": {"alarms": [1, 3]}})
        official = dict(positive=[1, 2], weak=[1], methods={"test": {"alarms": [2]}})
        panels = {"S-NPP_day": {"released": {"scan": released}, "fhs": {"scan": official}}}
        result = summarize(panels, labels)
        totals = {(r["budget"], r["stratum"], r["bin"], r["region"]): (r["reference"], r["exact"])
                  for r in result}
        self.assertEqual(totals["released", "all", "all", "all"], (3, 2))
        self.assertEqual(totals["fhs", "all", "all", "all"], (2, 1))
        self.assertEqual(totals["released", "abs_offset_s", "<=300", "all"], (2, 2))
        self.assertEqual(totals["fhs", "abs_offset_s", ">300", "all"], (1, 1))
        self.assertEqual(totals["fhs", "frp_mw", "missing", "all"], (0, 0))
        self.assertEqual(totals["released", "clear_sky", "edge", "se_asia"], (1, 1))
        for budget, expected in (("released", (3, 2)), ("fhs", (2, 1))):
            for axis in ("frp_mw", "abs_offset_s", "clear_sky"):
                parts = [v for (b, a, _, region), v in totals.items() if b == budget and a == axis and region == "all"]
                self.assertEqual(tuple(map(sum, zip(*parts))), expected)
        official["positive"] = [1, 3]
        with self.assertRaisesRegex(ValueError, "Changed references"):
            summarize(panels, labels)
