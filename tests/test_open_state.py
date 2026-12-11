import os
import unittest

import numpy as np

from ganglion import system as S
from ganglion.network import Layer, Network
from ganglion.parser import parse_file

HEATER = os.path.join(os.path.dirname(__file__), "..", "projects", "thermal_guard", "ai_design", "heater_open.gn")


class TestOpenModuleState(unittest.TestCase):
    def test_guard_clamps_outputs_and_next_states(self):
        p = parse_file(HEATER)  # duty int[0..10], state mem int[0..20]
        # duty = reading - 100, mem' = mem + target: both can leave their ranges
        W = np.array([[1, 0, 0, 0], [0, 1, 0, 1]], dtype=np.int64)
        net = Network(["reading", "target", "alarm", "mem"], ["duty", "mem'"],
                      [Layer(W, np.array([-100, 0], dtype=np.int64), False)])
        g = S.guard(p, net)
        for x, want in (([0, 0, 0, 0], [0, 0]), ([105, 3, 0, 4], [5, 7]), ([300, 280, 1, 20], [10, 20])):
            self.assertEqual([int(v) for v in g.forward(x)], want)


if __name__ == "__main__":
    unittest.main()
