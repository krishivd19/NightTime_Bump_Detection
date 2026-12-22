import unittest
from filter_b1 import RoadFilter


class FilterTest(unittest.TestCase):
    def test_gate(self):
        f = RoadFilter()
        a = [30, 60, 70, 67, 0.5]
        b = [32, 65, 71, 71, 0.4]
        self.assertEqual(f.step([[15, 10, 75, 15, 0.8]], 100, 100, 0), ([], []))
        self.assertEqual(f.step([a], 100, 100, 0.1), ([a], []))
        self.assertEqual(f.step([b], 100, 100, 0.13)[1], [])
        self.assertEqual(f.step([b], 100, 100, 0.18)[1], [b])
        self.assertEqual(f.step([], 100, 100, 0.22)[1], [])
        self.assertEqual(f.step([b], 100, 100, 0.5)[1], [])
        self.assertEqual(f.step([b], 100, 100, 0)[1], [])

    def test_unrelated(self):
        f = RoadFilter()
        f.step([[24, 75, 45, 80, 0.9]], 100, 100, 0)
        self.assertEqual(f.step([[55, 75, 76, 80, 0.9]], 100, 100, 0.1)[1], [])


if __name__ == "__main__":
    unittest.main()
