import os
import statistics
import sys
import time
import unittest

import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline import thermal_pipeline


# unittest style, pytest runs these too with their own test database
class TestPipelineRobustness(unittest.TestCase):

    def setUp(self):
        self.pipe = thermal_pipeline()
        self.pipe.process_frames()

    def test_corrupted_and_empty_inputs(self):
        res_null = self.pipe.process_frames(None, None)
        self.assertIsInstance(res_null, list)

        empty_arr = np.array([])
        res_empty = self.pipe.process_frames(empty_arr, empty_arr)
        self.assertIsInstance(res_empty, list)

        odd_shape = np.zeros((10, 10, 1), dtype=np.uint8)
        res_odd = self.pipe.process_frames(odd_shape, odd_shape)
        self.assertIsInstance(res_odd, list)

        pitch_black = np.zeros((480, 640, 3), dtype=np.uint8)
        res_black = self.pipe.process_frames(pitch_black, pitch_black)
        self.assertEqual(len(res_black), 0)

    def test_rubble_clutter_scene(self):
        rgb_rubble = np.random.randint(0, 50, (480, 640, 3), dtype=np.uint8)
        thermal_rubble = np.random.randint(0, 80, (480, 640, 3), dtype=np.uint8)

        cv2.rectangle(thermal_rubble, (200, 150), (260, 250), (255, 255, 255), -1)

        res = self.pipe.process_frames(rgb_rubble, thermal_rubble)
        self.assertGreaterEqual(len(res), 1)

    # speed depends on the computer, so this only runs when asked for with NEUSE_TIMING_TESTS=1
    @unittest.skipUnless(os.environ.get("NEUSE_TIMING_TESTS"), "timing checks run with NEUSE_TIMING_TESTS=1")
    def test_e2e_stream_latency(self):
        raw_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        _, encoded_buffer = cv2.imencode('.jpg', raw_frame)

        # time many runs and use the median so one slow run from background work does not fail the test
        timings = []
        for _ in range(20):
            t0 = time.perf_counter()
            decoded_rgb = cv2.imdecode(encoded_buffer, cv2.IMREAD_COLOR)
            self.pipe.process_frames(decoded_rgb, decoded_rgb)
            timings.append((time.perf_counter() - t0) * 1000)
        e2e_lat = statistics.median(timings)

        print(f"\n[E2E Stream Profile] Ingestion + Decode + Processing Latency: {e2e_lat:.2f}ms median of 20 runs")
        self.assertLess(e2e_lat, 15.0)

if __name__ == "__main__":
    unittest.main()
