import unittest

import numpy as np

from Forward_mode import gaussian_airy_convolution


class DivergenceTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-6.0, 6.0, 2401)
        self.dx = self.x[1] - self.x[0]

    def test_zero_divergence_preserves_legacy_result(self):
        legacy = gaussian_airy_convolution(self.x, 0.67, 2.0)
        explicit_zero = gaussian_airy_convolution(
            self.x, 0.67, 2.0, divergence_half_angle=0.0
        )
        np.testing.assert_array_equal(legacy, explicit_zero)

    def test_divergent_response_is_normalized_and_shifted(self):
        zero = gaussian_airy_convolution(self.x, 0.67, 2.0)
        divergent = gaussian_airy_convolution(
            self.x, 0.67, 2.0, divergence_half_angle=0.88e-3
        )
        self.assertAlmostEqual(np.trapz(divergent, dx=self.dx), 1.0, places=10)
        self.assertGreater(self.x[np.argmax(divergent)], self.x[np.argmax(zero)])
        self.assertLess(np.max(divergent), np.max(zero))

    def test_invalid_divergence_is_rejected(self):
        with self.assertRaises(ValueError):
            gaussian_airy_convolution(
                self.x, 0.67, 2.0, divergence_half_angle=-1e-3
            )


if __name__ == "__main__":
    unittest.main()
