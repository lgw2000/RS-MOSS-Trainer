"""CPU tests for the table of gradient sizes. check_midrun.py tests the log itself in the real training loop."""
import unittest

from rs_moss.gradlog import report


class GradientTests(unittest.TestCase):
    def test_report(self):
        row = lambda norm, marked, noise=.7: dict(step=1, size=[64, 64], marked=marked, noise=noise, norm=norm, limit=1.)
        text = report([row(.4, False), row(1.2, True), row(float("nan"), True), row(3., False, .95)])
        self.assertIn("스텝 3개, 제한 1", text)
        self.assertIn("✗ 기울기가 숫자가 아닌 스텝 1개", text)
        self.assertIn("✗", report([row(float("inf"), True)]))
        self.assertIn("아직 기록이 없습니다", report([]))
        self.assertIn("| 0.55~0.85 | 2 | 50% | 0.8 | 1.2 (1) | 0.4 (1) | 3.00배 → 2.50배 |", text)
        self.assertIn("| 0.85~1 | 1 | 100% | 3 |  (0) | 3 (1) |  |", text)
        self.assertNotIn("| 0~", text)


if __name__ == "__main__":
    unittest.main()
