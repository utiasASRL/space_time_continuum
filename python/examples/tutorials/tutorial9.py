"""Tutorial 9: changing a prior's factors.

A prior is a model like any other: it adds factors to the graph each estimate. The WNOA prior
builds its factors in four hooks, each a method that a subclass can override:
  - unaryFactors(base): on a row's base node, towards PriorOptions.base_start_point (Q0);
  - timeFactors(previous, node, n): between a node and the same node one row earlier (Q1, Q3);
  - spaceFactors(previous, node, segment): between neighbouring nodes of a row (Q2, Q4);
  - nodeFactors(node, previous, n): anything else per new node (none by default; tutorial 12).
The prior still sets every node's initial guess itself, so a hook only adds factors, on variables
that already exist. Call the base class's hook (super()) to keep its factors. Each hook returns a
list of GTSAM factors, so the optimization stays in C++.

Here we model a pre-curved tube (e.g. a shape-set nitinol tube): at rest it is not straight but
curved at 3 rad/m. We keep the WNOA space factors and add, on each segment's far node, a soft pull
of its strain towards that curvature. Nothing is measured: a stock robot next to it stands
straight, while the pre-curved one takes its resting shape.

Usage: python tutorial9.py [--headless]
"""

import math
import sys

import gtsam
import numpy as np

import spacetime as st
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]
END_TIME = 1.0  # [s]


class PrecurvedPrior(wnoa.Prior):
    """A WNOA prior whose resting shape is a constant curvature instead of straight."""

    def __init__(self, length, nodes, options, curvature):
        super().__init__(length, nodes, options)
        # The tube's resting strain [rot, trans]: bending about body y, unit stretch along x.
        self.rest = np.array([0.0, curvature, 0.0, 1.0, 0.0, 0.0])
        self.noise = gtsam.noiseModel.Isotropic.Sigma(6, 0.05)

    def spaceFactors(self, previous, node, segment):
        factors = super().spaceFactors(previous, node, segment)  # keep the WNOA space factors
        # GTSAM's prior factor on the node's strain variable (its real key: a prior's factors are on
        # the graph's variables, not on interpolated placeholders as a sensor's are).
        return factors + [gtsam.PriorFactorVector6(node.strainKey(), self.rest, self.noise)]


def options_at(x):
    options = wnoa.PriorOptions()
    options.base_start_point.pose(gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(x, 0, 0)))  # upright
    return options


def main(headless=False):
    stock = wnoa.Prior(LENGTH, 6, options_at(-0.1))
    precurved = PrecurvedPrior(LENGTH, 6, options_at(0.1), curvature=3.0)
    for prior in (stock, precurved):
        prior.state().lock("pose", 0.0)

    estimator = st.Estimator(st.EstimatorOptions())
    estimator.addPrior(stock)
    estimator.addPrior(precurved)

    session_options = st.SessionOptions()
    session_options.end_time = END_TIME  # with no data, the end time must be given
    session_options.period = 0.1
    session = st.Session(session_options)
    if headless:
        session.start(estimator)
    else:
        session.start(estimator, st.Visualizer(estimator))
    session.join()

    snapshot = estimator.getSnapshot()
    print(f"Mid-robot curvature: stock {stock.query(END_TIME, LENGTH / 2, snapshot).epsilon()[1]:.3g} rad/m, "
          f"pre-curved {precurved.query(END_TIME, LENGTH / 2, snapshot).epsilon()[1]:.3g} rad/m")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])
