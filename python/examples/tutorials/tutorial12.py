"""Tutorial 12: a node type of your own (C++ only).

Each node of a robot's state holds the variables its prior estimates: for the WNOA prior a pose, a
strain and a velocity. A node type derived from the prior's own may add variables, estimated at
every node alongside them: a sensor bias, a temperature, a tendon tension...

Three things make a new variable part of the problem:
  1. Registering it: the node's constructor calls registerVariable, which gives it a key.
  2. An initial guess: the prior calls the node's initializeVariables once per new node, after
     setting the WNOA variables' guesses.
  3. Factors: the prior knows nothing about the new variable, so it adds none on it. A prior
     derived from the WNOA one adds them in its nodeFactors hook (tutorial 9). A variable is
     observable only if its factors determine it: with no factor at all the solve is singular.

Node types are C++ templates: a prior is compiled for its node type (WNOA::Prior<BiasNode>), so a
node type cannot be defined in Python, and the Python package binds the stock nodes only. The
C++ tutorial, examples/tutorials/tutorial12.cpp, gives each node of a WNOA robot a bias this way.

From Python, the closest is a model of your own owning the extra variables (types.Model, with
extendState adding them and getNewFactors their factors), keyed per node time with the prior's
nodes in view (prior.state().snapshotEstimationNodes()), and factors on both, as in tutorial 9.

Usage: python tutorial12.py
"""

from pathlib import Path


def main():
    cpp = Path(__file__).resolve().parents[3] / "examples" / "tutorials" / "tutorial12.cpp"
    print(__doc__)
    print(f"See {cpp}" + ("" if cpp.exists() else " (in the spacetime repository)"))


if __name__ == "__main__":
    main()
