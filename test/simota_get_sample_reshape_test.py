# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Regression test: SimOTAAssigner.get_sample used np.ndarray.resize() to reshape
# a 1-D gt_bboxes. resize() is in-place, returns None, and rejects a -1 dimension,
# so this path always raised instead of producing valid boxes.

import unittest

import numpy as np

from ppdet.modeling.assigners.simota_assigner import SimOTAAssigner


class TestSimOTAGetSample(unittest.TestCase):
    def test_1d_gt_bboxes_get_sample(self):
        assigner = SimOTAAssigner()
        # 1-D gt_bboxes (4 elements = one box); pos index 0
        gt_bboxes = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        pos_inds = np.array([0])
        pos_gt_inds = np.array([0])
        result = assigner.get_sample(pos_inds, pos_gt_inds, gt_bboxes)
        # get_sample returns (pos_inds, neg_inds, pos_gt_bboxes, pos_assigned_gt_inds)
        boxes = result[2]
        self.assertEqual(boxes.shape, (1, 4))
        np.testing.assert_allclose(boxes[0], gt_bboxes, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
