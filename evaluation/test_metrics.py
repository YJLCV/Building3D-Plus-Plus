"""Run with python -m unittest -v. Set BUILDING3D_TEST_GPU=1 to include CUDA."""

import os
import unittest

import numpy as np

import geometry
import semantic


class SemanticTests(unittest.TestCase):
    def test_projected_labels_and_distance_gate(self):
        # Face label 6 is Balcony, the fifth class in LoD3.0. The last GT
        # sample is ignored, whereas an unknown prediction is still an error.
        pred = np.array([6, -100, 0, 3, 0])
        gt = np.array([0, 6, 6, -100])
        pairs = (
            np.array([.02, .01, .03, .01, .04]), np.array([1, 2, 0, 3, 0]),
            np.array([.03, .02, .01, .01]), np.array([2, 0, 1, 3]),
        )
        s = semantic.evaluate(pred, gt, semantic.CLASSES["3.0"], pairs)
        self.assertEqual(s["confusion"][4], [0, 0, 0, 0, 1, 1])
        self.assertEqual(s["class_iou"], [1, None, None, None, .5])
        self.assertEqual(s["miou"], .75)
        self.assertEqual(s["ignored_gt_samples"], 1)
        self.assertEqual(s["unknown_pred_samples"], 1)
        # OA counts the distant Wall match; only the inclusive .02 match
        # contributes to the distance-gated scores.
        self.assertAlmostEqual(s["oa"], 2 / 3)
        self.assertEqual(s["precision_002"], 1 / 4)
        self.assertAlmostEqual(s["recall_002"], 1 / 3)
        self.assertAlmostEqual(s["f1_002"], 2 / 7)

    def test_pooled_and_building_means_differ(self):
        def building(pred, gt):
            d, idx = np.zeros(len(gt)), np.arange(len(gt))
            return semantic.evaluate(
                np.array(pred), np.array(gt), semantic.CLASSES["3.3"], (d, idx, d, idx)
            )

        scores = semantic.aggregate([
            building([7, 7, 7], [7, 7, 7]),
            building([1], [7]),
            building([0], [-100]),
        ])
        self.assertEqual(scores["oa"], .75)
        self.assertEqual(scores["f1_002"], .75)
        self.assertEqual(scores["mean_building_oa"], .5)
        self.assertEqual(scores["shape_miou"], .5)
        # A predicted-only class has zero IoU but no defined class recall.
        self.assertEqual(scores["class_iou"][1], 0)
        self.assertEqual(scores["miou"], .375)
        self.assertEqual(scores["mean_class_accuracy"], .75)
        self.assertEqual(scores["gt_class_total"][7], 4)


class GeometryTests(unittest.TestCase):
    def test_directional_distances(self):
        s = geometry._metrics("surface", np.array([.005, .015]), np.array([.002, .005]), .005)
        self.assertAlmostEqual(s["surface_cd"], .0135)
        self.assertEqual(s["surface_hd"], .015)
        self.assertAlmostEqual(s["surface_mde"], .0035)
        self.assertEqual(s["surface_precision"], .5)
        self.assertEqual(s["surface_recall"], 1)
        self.assertAlmostEqual(s["surface_f1"], 2 / 3)

    def test_missing_edges_are_not_zero_scores(self):
        scores = geometry._metrics("edge", np.array([]), np.array([]), .005)
        self.assertTrue(all(np.isnan(value) for value in scores.values()))

    @unittest.skipUnless(os.getenv("BUILDING3D_TEST_GPU") == "1", "CUDA test is opt-in")
    def test_cuda_tie_break_across_tree_leaves(self):
        import nearest

        # The two nearest points lie in different leaves. Row 0 must win.
        points = np.zeros((64, 3))
        points[::2, 0] = -np.arange(1, 33)
        points[1::2, 0] = np.arange(1, 33)
        dp, ip, dg, ig = nearest.nearest(np.zeros((1, 3)), points)
        np.testing.assert_array_equal(dp, [1.])
        np.testing.assert_array_equal(ip, [0])
        np.testing.assert_array_equal(dg, np.abs(points[:, 0]))
        np.testing.assert_array_equal(ig, np.zeros(64, dtype=int))


if __name__ == "__main__":
    unittest.main()
