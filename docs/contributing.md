# Contributing

We are open to contributions from third parties! If you have written a sensor, actuator or prior that others would find useful, please open a pull request with it. To discuss an idea or request a feature first, [open an issue](https://github.com/utiasASRL/space_time_continuum/issues).

This page shows how to write each kind of model, with a worked example in C++ and in Python, and then what a pull request should include. Each example is complete: the C++ classes compile against `#include <spacetime>`, and the Python classes run with the `spacetime` package. The [tutorials](tutorials.md) walk through more of them as full programs (see [Further worked examples](#further-worked-examples)).

Every model adds factors to the estimator's [GTSAM](https://gtsam.org/) factor graph. Sensors and actuators write their factors on *interpolated keys*: placeholders for the robot's state at the measurement's time and arclength, which may fall between the prior's nodes. The prior resolves them by interpolation, so a sensor or actuator never needs to know where the nodes are. A prior writes its factors on the graph's real variables, its nodes. Python models should build their factors from existing C++ factors (GTSAM's or the library's), so that factor evaluation stays in C++.

## Writing a sensor

A sensor derives from `Spacetime::Sensors::SensorBase` (Python: `sensors.SensorBase`) and overrides one function, `getFactor(measurement)`. It returns one GTSAM factor per measurement, on the interpolated keys of the prior it measures (here `WNOA::InterpolatedKeys::Pose()`, the robot's pose at the measurement's time and arclength). The constructor takes an optional covariance R: `noiseModel(measurement, dim)` returns R if it was given, or else the measurement's own covariance.

The example is a 3-DOF position sensor, such as an electromagnetic tracker coil on the backbone. Each measurement is the coil's position in the world frame, and its factor is GTSAM's `PoseTranslationPrior` on the interpolated pose.

C++:

```cpp
#include <gtsam/slam/PoseTranslationPrior.h>
#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using Keys = Spacetime::ContinuumRobots::WNOA::InterpolatedKeys<gtsam::Pose3>;

/// A 3-DOF position sensor (e.g. an electromagnetic tracker coil) on the backbone. Each
/// measurement's value is the coil's position in the world frame (3 x 1) [m].
class PositionSensor : public Spacetime::Sensors::SensorBase
{
public:
    /// `covariance`: R (3 x 3) [m^2], used for every measurement; without it, each measurement's own.
    PositionSensor(std::shared_ptr<Prior> prior, std::optional<Eigen::MatrixXd> covariance = std::nullopt)
        : Spacetime::Sensors::SensorBase(std::move(prior), std::move(covariance)) {}

    gtsam::NoiseModelFactor::shared_ptr getFactor(const pMeasurementType measurement) const override
    {
        const gtsam::SharedNoiseModel noise = noiseModel(measurement, 3); // R, or else the measurement's covariance
        const gtsam::Point3 position(measurement->value);
        // GTSAM's translation prior on the interpolated pose at the measurement's (time, arclength).
        return std::make_shared<gtsam::PoseTranslationPrior<gtsam::Pose3>>(Keys::Pose(), position, noise);
    }
};

// A coil at s = 0.25 m, measured at t = 0.1 s:
auto sensor = std::make_shared<PositionSensor>(prior, Eigen::MatrixXd(Eigen::Matrix3d::Identity() * 1e-6));
sensor->addMeasurement(0.25, 0.1, gtsam::Point3(0.01, 0.0, 0.24));
estimator.addSensor(sensor);
```

Python:

```python
import gtsam
import numpy as np
from spacetime import sensors
from spacetime.continuum_robots import wnoa

class PositionSensor(sensors.SensorBase):
    """A 3-DOF position sensor (e.g. an electromagnetic tracker coil) on the backbone.

    Each measurement's value is the coil's position in the world frame (3 x 1) [m].
    Constructed as SensorBase is: PositionSensor(prior, covariance=R), R being 3 x 3 [m^2].
    """

    def getFactor(self, measurement):
        noise = self.noiseModel(measurement, 3)  # R, or else the measurement's own covariance
        position = np.asarray(measurement.value, dtype=float).reshape(3)
        # GTSAM's translation prior on the interpolated pose at the measurement's (time, arclength).
        return gtsam.PoseTranslationPrior3D(wnoa.InterpolatedKeys.Pose(), position, noise)

# A coil at s = 0.25 m, measured at t = 0.1 s:
sensor = PositionSensor(prior, covariance=np.eye(3) * 1e-6)
sensor.addMeasurement(0.25, 0.1, np.array([0.01, 0.0, 0.24]))
estimator.addSensor(sensor)
```

The same sensor works on any prior with a pose: only the interpolated keys' type changes (`WNOV`, `WNOAQuasiStatic`, or an end effector's). See `PoseSensor`, `StrainSensor` and `GyroSensor` in `spacetime/estimator/sensor_models/` for the built-in sensors, and [tutorial 10](tutorials.md) for a sensor in a complete program.

## Writing an actuator

An actuator derives from `Spacetime::Actuators::ActuatorBase` (Python: `actuators.ActuatorBase`) and overrides one function, `getFactors(measurement, input_key)`. It differs from a sensor in three ways:

- It acts at several points of the robot at once, its `arclengths()`. Its factors use point-indexed interpolated keys: `Keys::Pose(i)` and `Keys::Strain(i)` stand for the robot's pose and strain at `arclengths()[i]`, at the measurement's time. The base class asks the prior to interpolate them all jointly, so a factor on several points sees their correlated uncertainty.
- Each measured input becomes a variable of its own (`input_key`, of dimension `input_dim`). The base class ties it to the measurement with a prior factor weighted by the actuator's covariance R, so `getFactors` only relates the input to the robot's state.
- Its measurements have no arclength of their own.

The example is a bending segment, such as a pneumatic chamber, whose input is its curvature about the body y axis. For each of its arclengths, a factor says that the robot's bending strain there equals the input. There is no stock GTSAM factor for this error, so the C++ version defines one, with its Jacobians.

C++:

```cpp
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using Keys = Spacetime::ContinuumRobots::WNOA::InterpolatedKeys<gtsam::Pose3>;

/// The bending strain about body y at one point, minus a commanded curvature (a 1-vector).
class CurvatureFactor : public gtsam::NoiseModelFactorN<gtsam::Vector6, gtsam::Vector>
{
public:
    CurvatureFactor(gtsam::Key strain, gtsam::Key command, const gtsam::SharedNoiseModel &noise)
        : gtsam::NoiseModelFactorN<gtsam::Vector6, gtsam::Vector>(noise, strain, command) {}

    gtsam::Vector evaluateError(const gtsam::Vector6 &strain, const gtsam::Vector &command,
                                gtsam::OptionalMatrixType H_strain, gtsam::OptionalMatrixType H_command) const override
    {
        if (H_strain)
            *H_strain = (gtsam::Matrix(1, 6) << 0, 1, 0, 0, 0, 0).finished();
        if (H_command)
            *H_command = -gtsam::Matrix::Identity(1, 1);
        return gtsam::Vector1(strain(1) - command(0));
    }

    gtsam::NonlinearFactor::shared_ptr clone() const override { return std::make_shared<CurvatureFactor>(*this); }
};

/// A bending segment (e.g. a pneumatic chamber) whose input is its curvature about body y [rad/m].
class CurvatureActuator : public Spacetime::Actuators::ActuatorBase
{
public:
    /// `arclengths`: where the segment's constant curvature holds [m]. `covariance`: R (1 x 1) [rad^2/m^2].
    CurvatureActuator(std::shared_ptr<Prior> prior, std::vector<double> arclengths, const Eigen::MatrixXd &covariance)
        : Spacetime::Actuators::ActuatorBase(std::move(prior), std::move(arclengths), /*input_dim=*/1, /*input_symbol=*/'c', covariance) {}

    InnerFactors getFactors(const Spacetime::Types::Measurement &, gtsam::Key input_key) const override
    {
        // How exactly the constant-curvature model holds [rad/m]; how well the input is measured is R.
        const auto model_noise = gtsam::noiseModel::Isotropic::Sigma(1, 0.1);
        InnerFactors factors;
        for (size_t i = 0; i < arclengths().size(); i++)
            factors.push_back(std::make_shared<CurvatureFactor>(Keys::Strain(i), input_key, model_noise));
        return factors;
    }
};

// A segment over the whole 0.3 m robot, commanded to 1.5 rad/m at t = 0.5 s:
auto segment = std::make_shared<CurvatureActuator>(prior, std::vector<double>{0.0, 0.1, 0.2, 0.3}, Eigen::MatrixXd::Constant(1, 1, 0.01));
segment->addMeasurement(0.0, 0.5, Eigen::MatrixXd::Constant(1, 1, 1.5)); // an actuator's measurement has no arclength: pass 0
estimator.addActuator(segment);
```

Python, with GTSAM's `CustomFactor` for the error:

```python
import gtsam
import numpy as np
from spacetime import actuators
from spacetime.continuum_robots import wnoa

def curvature_error(factor, values, H):
    """The bending strain about body y at one point, minus the commanded curvature."""
    strain = values.atVector6(factor.keys()[0])  # the interpolated strain, a 6-vector
    command = values.atVector(factor.keys()[1])
    if H is not None:
        H[0] = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
        H[1] = np.array([[-1.0]])
    return np.array([strain[1] - command[0]])

class CurvatureActuator(actuators.ActuatorBase):
    """A bending segment (e.g. a pneumatic chamber) whose input is its curvature about body y [rad/m]."""

    def __init__(self, prior, arclengths, covariance):
        super().__init__(prior, arclengths, input_dim=1, covariance=covariance)
        # How exactly the constant-curvature model holds [rad/m]; how well the input is measured is R.
        self.model_noise = gtsam.noiseModel.Isotropic.Sigma(1, 0.1)

    def getFactors(self, measurement, input_key):
        return [gtsam.CustomFactor(self.model_noise, [wnoa.InterpolatedKeys.Strain(i), input_key], curvature_error)
                for i in range(len(self.arclengths()))]

# A segment over the whole 0.3 m robot, commanded to 1.5 rad/m at t = 0.5 s:
segment = CurvatureActuator(prior, [0.0, 0.1, 0.2, 0.3], covariance=np.array([[0.01]]))
segment.addMeasurement(time=0.5, value=1.5)
estimator.addActuator(segment)
```

A `CustomFactor` calls back into Python every time it is evaluated, which is slow for large problems. It is the quickest way to try out a new error; once it works, write the factor in C++ (as above) and bind it, as the library's `actuators.TendonLengthFactor` is. See `KinematicTendon` in `spacetime/estimator/actuation_models/` for the built-in tendon, and [tutorial 11](tutorials.md) for an actuator in a complete program.

## Writing a prior

A prior owns the robot's state: it adds the nodes on the time-arclength grid, their initial guesses and the factors between them. The simplest way to change one is to derive from an existing prior and override one of its factor hooks, so that the rest (the nodes, interpolation, marginalization) stays the same. `WNOA::Prior` (Python: `wnoa.Prior`) builds its factors in four of them:

- `unaryFactors(base)`: on a row's base node.
- `timeFactors(previous, node, n)`: between a node and the same node one row (estimate) earlier.
- `spaceFactors(previous, node, segment)`: between neighbouring nodes of a row.
- `nodeFactors(node, previous, n)`: anything else per new node (nothing by default).

Each returns a list of GTSAM factors on the nodes' real keys (`node->poseKey()`, `node->strainKey()`, `node->velocityKey()`). Call the base class's hook to keep its factors.

The example is a prior for a backbone that neither stretches nor shears, as with most tendon-driven robots: on every node, a factor holds the translational part of the strain at `[1, 0, 0]` and leaves bending and twist to the WNOA factors.

C++:

```cpp
#include <gtsam/nonlinear/PriorFactor.h>
#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;

/// A WNOA prior for a backbone that neither stretches nor shears: each node's translational
/// strain is held at [1, 0, 0], while bending and twist are left to the WNOA factors.
class InextensiblePrior : public Prior
{
public:
    InextensiblePrior(double length, unsigned nodes, const Options &options, double sigma = 1e-4)
        : Prior(length, nodes, options),
          // Strain is [rotational, translational]: loose on bending and twist, tight on stretch and shear.
          m_noise(gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector6() << 1e3, 1e3, 1e3, sigma, sigma, sigma).finished())) {}

    Factors nodeFactors(const std::shared_ptr<NodeType> &node, const std::shared_ptr<NodeType> &previous, unsigned n) const override
    {
        Factors factors = Prior::nodeFactors(node, previous, n); // keep the base class's factors
        factors.push_back(std::make_shared<gtsam::PriorFactor<gtsam::Vector6>>(
            node->strainKey(), Spacetime::ContinuumRobots::straightStrain<gtsam::Pose3>(), m_noise));
        return factors;
    }

private:
    gtsam::SharedNoiseModel m_noise;
};

auto prior = std::make_shared<InextensiblePrior>(0.3, 6, Prior::Options());
prior->state()->lock("pose", 0.0); // a fixed base
estimator.addPrior(prior);
```

Python:

```python
import gtsam
import numpy as np
from spacetime.continuum_robots import wnoa

class InextensiblePrior(wnoa.Prior):
    """A WNOA prior for a backbone that neither stretches nor shears."""

    def __init__(self, length, nodes, options, sigma=1e-4):
        super().__init__(length, nodes, options)
        # Strain is [rotational, translational]: loose on bending and twist, tight on stretch and shear.
        self.noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e3, 1e3, 1e3, sigma, sigma, sigma]))
        self.straight = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])

    def nodeFactors(self, node, previous, n):
        factors = super().nodeFactors(node, previous, n)  # keep the base class's factors
        return factors + [gtsam.PriorFactorVector6(node.strainKey(), self.straight, self.noise)]

prior = InextensiblePrior(0.3, 6, wnoa.PriorOptions())
prior.state().lock("pose", 0.0)  # a fixed base
estimator.addPrior(prior)
```

Sensors and actuators written for the WNOA prior work on a derived prior unchanged. A prior of a different kind (other variables, another motion model) is a larger piece of work: it derives from `ContinuumRobots::GridPriorBase` with its own state, node values, interpolator and interpolated keys. `WNOV` and `WNOAQuasiStatic` in `spacetime/estimator/continuum_robot_models/` are the smallest complete examples to start from, and [tutorial 12](tutorials.md) shows a node type with an extra variable of its own.

## Further worked examples

The [tutorials](tutorials.md) are complete programs in both languages, in [`examples/tutorials/`](https://github.com/utiasASRL/space_time_continuum/tree/main/examples/tutorials) and [`python/examples/tutorials/`](https://github.com/utiasASRL/space_time_continuum/tree/main/python/examples/tutorials). The ones on extending the library:

| Tutorial | Shows |
|---|---|
| 9 | A WNOA prior that overrides `spaceFactors` to make the robot precurved. |
| 10 | A pose sensor derived from `SensorBase`, measured between nodes and between estimates. |
| 11 | A tendon derived from `ActuatorBase`, with factors on several points interpolated jointly. |
| 12 | A node type with an extra variable per node (a bias), its initial guess and its `nodeFactors` (C++ only). |
| 13 | A sensor of your own that estimates a constant (a `ConstantBias`), e.g. a sensor's extrinsic calibration. |
| 14 | A sensor of your own that estimates an unknown that drifts in time (a `BiasModel`). |

## Submitting a contribution

A new model belongs in the C++ library, so that both languages can use it. In your pull request, please include:

- The model in a single header in its folder: `spacetime/estimator/sensor_models/<Name>.hpp`, `actuation_models/<Name>.hpp` or `continuum_robot_models/`, with a line for it in that folder's aggregation header (e.g. `sensor_models/sensor_models`).
- Docstrings, including at the top of the file what the model is for and any requirements on the data format, hardware, etc.
- Unit tests in `tests/<Name>Tests.cpp`. Check each new factor's Jacobians numerically; `tests/NumericalDifferentiation.hpp` helps with this.
- \[Optional\] Python bindings in `python/src/bind_*.cpp`, with the stubs regenerated (`cmake --build build --target python-stubs`) and a test in `python/tests/`.
- \[Optional\] Information at the top of the file on how to cite you.

See [Installation](../INSTALL.md) for building from source and running the tests.
