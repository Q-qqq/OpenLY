#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test script to verify Segment, KeyPoint, Segments, KeyPoints integration
"""

import sys
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from openly.modules.annotation.contracts.LYSegment import Segment, Segments
from openly.modules.annotation.contracts.LYKeyPoint import KeyPoint, KeyPoints


def test_segment():
    """Test Segment class"""
    print("Testing Segment...")

    points = [[0, 0], [10, 0], [10, 10], [0, 10]]
    seg = Segment(points)

    assert len(seg) == 4, f"Segment length should be 4, got {len(seg)}"
    assert seg.points.shape == (4, 2), f"Segment points shape should be (4, 2), got {seg.points.shape}"

    seg.mul(2.0)
    assert np.isclose(seg.points[1, 0], 20), f"After mul(2.0), x should be 20, got {seg.points[1, 0]}"

    seg.add([5, 5])
    assert np.isclose(seg.points[0, 0], 5), f"After add([5,5]), x should be 5, got {seg.points[0, 0]}"

    print("  [PASS] Segment tests passed")


def test_segments():
    """Test Segments collection"""
    print("Testing Segments...")

    seg1 = Segment([[0, 0], [10, 0], [10, 10]])
    seg2 = Segment([[20, 20], [30, 20], [30, 30]])
    segments = Segments([seg1, seg2])

    assert len(segments) == 2, f"Segments length should be 2, got {len(segments)}"
    assert segments.segments_objects[0] is seg1, "Should access segment objects"

    print("  [PASS] Segments tests passed")


def test_keypoint():
    """Test KeyPoint class — [M, 3] format"""
    print("Testing KeyPoint...")

    # M=1: single keypoint from 1D list [x, y, confidence]
    kp = KeyPoint([10.5, 20.3, 0.95])
    assert len(kp) == 1, f"KeyPoint M should be 1, got {len(kp)}"
    assert kp.points.shape == (1, 3), f"points shape should be (1,3), got {kp.points.shape}"
    assert np.isclose(kp.x, 10.5) and np.isclose(kp.y, 20.3) and np.isclose(kp.confidence, 0.95), \
        f"x={kp.x}, y={kp.y}, conf={kp.confidence}"

    # to_tensor
    tensor = kp.to_tensor()
    assert tensor.shape == (1, 3), f"to_tensor shape should be (1,3), got {tensor.shape}"

    # mul scales x,y but not confidence
    kp.mul(2.0)
    assert np.isclose(kp.x, 21.0), f"After mul(2.0), x should be 21.0, got {kp.x}"
    assert np.isclose(kp.confidence, 0.95), f"Confidence unchanged, got {kp.confidence}"

    # M=3: multiple keypoints per object
    kp_multi = KeyPoint([[0, 0, 0.9], [10, 10, 0.8], [20, 20, 0.7]])
    assert len(kp_multi) == 3, f"Multi-keypoint M should be 3, got {len(kp_multi)}"
    assert kp_multi.points.shape == (3, 3)

    # bounding_box
    box = kp_multi.bounding_box()
    assert box.x1 == 0 and box.y1 == 0 and box.x2 == 20 and box.y2 == 20, \
        f"bounding_box should be (0,0,20,20), got {box}"

    # [M, 2] → auto-add confidence=1.0
    kp_2d = KeyPoint([[0, 0], [10, 10]])
    assert kp_2d.points.shape == (2, 3)
    assert np.isclose(kp_2d.confidence, 1.0)

    print("  [PASS] KeyPoint tests passed")


def test_keypoints():
    """Test KeyPoints collection"""
    print("Testing KeyPoints...")

    # From List[KeyPoint]
    kp1 = KeyPoint([10, 20, 0.9])
    kp2 = KeyPoint([30, 40, 0.8])
    kp3 = KeyPoint([50, 60, 0.7])
    keypoints = KeyPoints([kp1, kp2, kp3])

    assert len(keypoints) == 3
    assert keypoints.keypoints[0] is kp1
    assert keypoints.keypoints_tensor.shape == (3, 1, 3)

    # From [N, 3] array (auto-expands to [N, 1, 3])
    arr = np.array([[10, 20, 0.9], [30, 40, 0.8]], dtype=np.float32)
    kps_from_arr = KeyPoints(arr)
    assert len(kps_from_arr) == 2
    assert len(kps_from_arr.keypoints[0]) == 1  # M=1

    # From [N, M, 3] array
    arr3d = np.array([[[0, 0, 0.9], [10, 10, 0.8]],
                       [[20, 20, 0.7], [30, 30, 0.6]]], dtype=np.float32)
    kps_3d = KeyPoints(arr3d)
    assert len(kps_3d) == 2  # N=2
    assert len(kps_3d.keypoints[0]) == 2  # M=2

    # Operations
    keypoints.mul(2.0)
    assert np.isclose(keypoints.keypoints[0].x, 20.0)

    # Indexing
    sub = keypoints[0]
    assert len(sub) == 1 and np.isclose(sub.keypoints[0].x, 20.0)

    # to_bboxes
    boxes = keypoints.to_bboxes()
    assert len(boxes) == 3

    print("  [PASS] KeyPoints tests passed")


if __name__ == "__main__":
    try:
        test_segment()
        test_segments()
        test_keypoint()
        test_keypoints()
        print("\n" + "=" * 50)
        print("[PASS] All tests passed successfully!")
        print("=" * 50)
    except Exception as e:
        print(f"\n[FAIL] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
