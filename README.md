
<div align="center">

<img src="docs/images/title_figure.png" alt="A continuum robot pushed by hand above the estimated shape and uncertainty at each instant" width="800" height="auto" />
<h1>Space-Time Continuum</h1>

<p>
A continuous-time-and-space state estimation framework for real-time dynamic state estimation of continuum robots.
</p>
  
<h4>
    <a href="https://utiasasrl.github.io/space_time_continuum/">Documentation</a>
    <span> · </span>
    <a href="https://arxiv.org/src/2510.01381v2/anc/video_reduced.mp4">View Demo</a>
    <span> · </span>
    <a href="https://github.com/utiasASRL/space_time_continuum/issues">Report Bug</a>
    <span> · </span>
    <a href="https://github.com/utiasASRL/space_time_continuum/issues">Request Feature</a>
</h4>
<h4>
    <a href="https://arxiv.org/abs/2510.01381">Paper 1</a>
    <span> · </span>
    <a href="https://arxiv.org/pdf/2510.26623">Paper 2</a>
    <span> · </span>
    <a href="https://www.roboticsproceedings.org/rss22/p050.pdf">Paper 3</a>
</h4>
</div>

<br />

<!-- Table of Contents -->
# Table of Contents

- [About](#about)
- [Quick Start](#quick-start)
- [Installation](INSTALL.md): building from source, the tests, the documentation, and using spacetime from another CMake project
- [Getting Started](docs/getting_started.md): the core concepts, minimal examples in C++ and Python, interfaces, the visualizer and the demos
- [Tutorials](docs/tutorials.md): fourteen short programs in C++ and Python, one idea each, from a first robot to custom sensors, priors and ROS2
- [Contributing](#contributing)
- [FAQ](#faq)
- [Publications](#publications)
- [Contact](#contact)
- [Acknowledgements](#acknowledgements)
- [License](#license)
- [Changelog](CHANGELOG.md)

<br>

## About

Space-Time Continuum is a continuous-time-and-space estimator for real-time estimation of continuum robots. It runs in real time, and its accuracy is competitive with state-of-the-art estimation methods. The theory behind this work, and details on how to cite this package, are in the works listed in the [publications](#publications) section. This project remains active, with further releases expected in the coming months and years.

### Technical Description

The estimator solves a maximum a posteriori (MAP) problem by factor-graph optimization, built on [GTSAM](https://gtsam.org/). The robot's state is estimated on a grid of nodes in time and arclength. Prior factors between neighbouring nodes approximate the spatial and temporal dynamics of a Cosserat rod, and measurement factors attach each (possibly asynchronous) measurement to the nodes around it.

<p align="center">
<img src="docs/images/factor_graph.png" alt="Factor graph over a time-arclength grid of state nodes, with boundary, spatial, temporal and measurement factors" width="600" height="auto" />
</p>

The state (pose, strain and, depending on the prior, velocity) can be interpolated continuously in time and arclength: first in space between neighbouring nodes, then in time. This is used both during estimation, so a measurement may fall between estimated nodes, and when querying the result.

<p align="center">
<img src="docs/images/interpolation.png" alt="Querying the state between nodes by interpolating first in space, then in time" width="600" height="auto" />
</p>

Two ways of solving are supported: a batch solver and a sliding-window. The filter-based solver grows the factor graph and marginalizes old states, as shown in the figure below. The sliding-window filter of [2] is recovered by setting the marginalization window to be > 0s, whereas a classical filter is recovered by setting the window length to be = 0s.

<p align="center">
<img src="docs/images/factor_graph_sliding_window.png" alt="Sliding-window factor graph that marginalizes old states" width="1067" height="auto" />
</p>

The batch solver does not marginalize. Instead, it estimates over a fixed time period in one Levenberg-Marquardt solve. Because the estimator is a factor graph, users can add custom factors for sensors and measurement models this package does not include (see [contributing](#contributing)). For a complete description of the implementation, please see our [publications](#publications).

### When to Use Each Solver

| Scenario / Requirement | Batch                                                                                                                        | Filter (0s window)                                  | Sliding Window Filter (> 0s window)                                                                                    |
|------------------------|------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------|----------------------------------------------------------------------------------------------------------|
| Best for               | Offline problems with short durations that use sensors that are robust to local minima (e.g. FBGS, electromagnetic trackers) | Compute limited, real-time applications | Real-time applications using sensors that are susceptible to local minima (e.g. time-of-flight, cameras) |
| Computational cost     | High                                                                                                                         | Low                                     | Medium-Low, depending on window size                                                                      |
| Accuracy               | Highest provided a convex problem. Susceptible to local minima                                                               | Lowest                                  | Better with local minima                                                                                                     |
| `EstimatorOptions::smootherLag` | `Estimator::BATCH_LAG`                                                                                              | `0`                                     | Window length in seconds (`> 0`)                                                                         |

The sliding-window modes run GTSAM's fixed-lag smoothers. `EstimatorOptions::smoother` selects either `Smoother::Batch`, which re-solves the window with Levenberg-Marquardt at every step, or `Smoother::Incremental`, which uses iSAM2. Posterior covariances can also be extracted after every solve (`compute_covariance`).

### What is included

| Kind | Models |
|---|---|
| Continuum robots (`spacetime/estimator/continuum_robot_models/`) | `WNOA` (white-noise-on-acceleration, dynamic), `WNOV` (white-noise-on-velocity), `WNOAQuasiStatic` (quasi-static, no velocity); each prior is templated on its node type, which can be extended with variables of its own |
| Sensors (`spacetime/estimator/sensor_models/`) | `PoseSensor` (full or masked 6-DoF pose, e.g. electromagnetic trackers or motion capture), `GyroSensor` (optional bias), `AccelerometerSensor`, `IMUSensor` (a gyroscope and an accelerometer sharing one frame), `StrainSensor` (strain, e.g. fiber Bragg gratings) |
| Joints (`spacetime/estimator/joint_models/`) | `Joint` (rigid or spherical joint between two robots), `EndEffector` (a rigid body several robots attach to) |
| Actuators (`spacetime/estimator/actuation_models/`) | `KinematicTendon` (a single tendon: its measured length is compared with the straight-line path through its routing disks, evenly spaced or at given arclengths), or your own `Actuators::ActuatorBase` |
| Other | Estimated biases (`bias_models/Bias.hpp`, e.g. an accelerometer bias or a sensor extrinsic), locked (known) states |

The `WNOA` prior can build three kinds of factors, selected with `WNOA::PriorOptions::factor_type` (or `prior.wnoa.factor_type` in a config file):

| `FactorType` | Config | Factors |
|---|---|---|
| `WNOA` (default) | `"wnoa"` | The GP prior defined on the group, as in the TRO paper (space factor of Eq. 20). `continuum_robot_models/WNOA/` |
| `Legacy` | `"legacy"` | The same group factors with the original code's strain-velocity coupling term in the space factor. This is the form from the paper's original arxiv submission. |
| `Experimental` | `"experimental"` | A GP prior defined on the Lie algebra, built from GTSAM's `WnoaMotionFactor`, `BetweenFactor` and `PriorFactor`. `continuum_robot_models/WNOA/experimental/` |

<br>

## Quick Start

The quickest way to use spacetime is from Python, with a prebuilt wheel. Nothing gets compiled. You need:

- Linux x86_64 (including Google Colab), macOS (arm64 or x86_64) or Windows (AMD64)
- Python 3.10 or later. The release page lists which Python versions have a wheel
- For the visualizer window, OpenGL 3.2. Without a display, `VideoRenderer` renders offscreen through EGL or OSMesa (`apt-get install libosmesa6` on a machine with neither a display nor a GPU)
- For video export (optional), [ffmpeg](https://ffmpeg.org/) on `PATH`

GTSAM comes with the wheel, and VTK is installed as a dependency (the pip `vtk` package).

```bash
pip install spacetime-continuum -f https://github.com/utiasASRL/space_time_continuum/releases/expanded_assets/v1.0.0-alpha
```

The package is named `spacetime-continuum` and is imported as `spacetime`:

```python
import gtsam                  # the GTSAM module bundled with the wheel
from spacetime import *       # Estimator, Session, Visualizer, Renderer, continuum_robots, sensors, ...

estimator = Estimator()
estimator.addModel(continuum_robots.WNOAModel(0.4, 5))  # a 0.4 m robot with 5 nodes
session = Session()
window = Visualizer(estimator)  # draws the estimator's models
session.start(estimator, window)
session.join()                  # estimates, then shows the window until it is closed
```

- Don't `pip install gtsam` alongside it: that would replace the bundled module. Don't upgrade `vtk` separately either.
- `spacetime` on PyPI is an unrelated project. If it is installed, run `pip uninstall spacetime` first.
- In Colab, prefix the command with `%` or `!`, and restart the session if `spacetime` was imported before.

Next, [Getting Started](docs/getting_started.md) walks through a first estimate, and the [Tutorials](docs/tutorials.md) take it one idea at a time. To use the C++ library, or to build the Python bindings from source, see [Installation](INSTALL.md).

<br>


## Contributing

We are open to contributions from third parties!

### Adding a new sensor or measurement factor

If you have developed a new sensor model that you think others would find useful, feel free to open a pull request with it! A sensor derives from `Spacetime::Sensors::SensorBase` (`spacetime/estimator/sensor_models/SensorBase.hpp`) and implements `getFactor(measurement)`. This returns a GTSAM factor on the interpolated keys of the node type it measures (e.g. `ValuesT::InterpolatedKeys::Pose()`), and the prior handles the interpolation. Take an optional covariance R in the constructor (`SensorBase(stateful, covariance)`) and weight the factor with `noiseModel(measurement, dim)`, which uses R or else the measurement's covariance. See `PoseSensor`, `GyroSensor` and `StrainSensor` in `spacetime/estimator/sensor_models/` for reference. Check your factor's Jacobians numerically; `tests/NumericalDifferentiation.hpp` helps with this. In your pull request please include:

- The sensor, with its factor, in a single `spacetime/estimator/sensor_models/<SensorName>.hpp` file
- Docstrings, including at the top of the file a description of what the sensor is for, and any requirements on the data format, hardware, etc.
- Unit tests in `tests/<SensorName>Tests.cpp`
- \[Optional\] Information at the top of the file on how to cite you

### Adding a new actuator

An actuator derives from `Spacetime::Actuators::ActuatorBase` (`spacetime/estimator/actuation_models/ActuatorBase.hpp`) and overrides one method, `getFactors(measurement, input_key)`. Each measurement becomes an input variable (`input_key`), and `getFactors` returns its inner factors: each on the prior's interpolated keys at any of the actuator's arclengths, through the point-indexed keys (`Keys::Pose(i)` is the pose at `arclengths()[i]`), and on the input. One factor per point acts at each point independently; one factor on several points acts on all of them at once, as `KinematicTendon`'s tendon length does over its routing disks; the base interpolates them for you. In Python:

```python
class StrainActuator(actuators.ActuatorBase):
    def getFactors(self, measurement, input_key):
        noise = gtsam.noiseModel.Isotropic.Sigma(6, 1e-3)
        return [gtsam.CustomFactor(noise, [wnoa.InterpolatedKeys.Strain(i), input_key], strain_minus_input)
                for i in range(len(self.arclengths()))]
```

Put it in `spacetime/estimator/actuation_models/<ActuatorName>.hpp` (and add it to that folder's `actuation_models` aggregation header), with unit tests in `tests/<ActuatorName>Tests.cpp`, as for a sensor.

### Other contributions

Please [open an issue](https://github.com/utiasASRL/space_time_continuum/issues) to raise collaboration ideas and feature requests.

<br>

## FAQ

<details>
<summary><strong>Who is this project for?</strong></summary>

The project in its current state remains research focused. It is meant for people who work in state estimation, or who otherwise need a stochastic state estimator in their work.

</details>

<details>
<summary><strong>Is this code production-ready?</strong></summary>

This code has been used and tested in a research environment. The system is fast enough to run in real time, and interfaces for live use are provided (see [Threading and interfaces](docs/getting_started.md#threading-and-interfaces)). Even so, caution is advised for researchers wishing to use this repository in closed-loop control applications, as no formal safety guarantees are provided. If you are a researcher looking to use it in such an application, feel free to reach out to see if a collaboration is possible.

</details>

<details>
<summary><strong>How do I cite this work?</strong></summary>

See the [Publications](#publications) section of this README.

</details>

<details>
<summary><strong>I found a bug — what should I do?</strong></summary>

Please open an issue:
https://github.com/utiasASRL/space_time_continuum/issues

</details>


<br> 

## Publications

If you find this repository useful in your work, please consider citing the contributions that have made this repository possible.

Small changes to the code base since publication cause small deviations from the published numbers, but the conclusions of each work are unchanged. Older versions of the project used in each work are available on request.

---

### 📕 [1] A Stochastic Framework for Continuous-Time State Estimation of Continuum Robots

**Spencer Teetaert, Sven Lilge, Jessica Burgner-Kahrs, and Timothy D. Barfoot (2025)**

❓ This is the seminal work, introducing the batch estimation framework implemented in this repository. It is published in the IEEE Transactions on Robotics.

<p align="center">
<img src="docs/images/paper1_batch.png" alt="Batch estimation of a continuum robot from noisy, asynchronous measurements" width="500" height="auto" />
</p>

🔗 [https://arxiv.org/abs/2510.01381](https://arxiv.org/abs/2510.01381)

📂 Reproduce the results: see the [paper reproduction README](papers/a-stochastic-framework-for-continuous-time-estimation-of-continuum-robots/README.md). It is self-contained, with its own data, configurations, runner and scripts, and builds against the installed spacetime package (see [Using spacetime from another CMake project](INSTALL.md#using-spacetime-from-another-cmake-project)).


<details>
<summary>Abstract</summary>
State estimation techniques for continuum robots (CRs) typically involve using computationally complex dynamic models, simplistic shape approximations, or are limited to quasistatic methods. These approaches can be sensitive to unmodeled disturbances acting on the robot. Inspired by a factor-graph optimization paradigm, this work introduces a continuous-time stochastic state estimation framework for continuum robots. We introduce factors based on continuous-time kinematics that are corrupted by a white noise Gaussian process (GP). By using a simple robot model paired with high-rate sensing, we show adaptability to unmodeled external forces and data dropout. The result contains an estimate of the mean and covariance for the robot's pose, velocity, and strain, each of which can be interpolated continuously in both space and time. This same interpolation scheme can be used during estimation, allowing for inclusion of measurements that are asynchronous to the estimated states. Our method's inherent sparsity leads to a linear solve complexity with respect to time and interpolation queries in constant time. We demonstrate our method on a CR with gyroscope and pose sensors, highlighting its versatility in realworld systems.
</details>
<details>
<summary>BibTeX</summary>

```bibtex
@article{Teetaert2026a,
  author={Teetaert, Spencer and Lilge, Sven and Burgner-Kahrs, Jessica and Barfoot, Timothy D.},
  journal={IEEE Transactions on Robotics},
  title={A Stochastic Framework for Continuous-Time State Estimation of Continuum Robots},
  year={2026},
  volume={},
  number={},
  pages={1-20},
  keywords={Robots;Measurement;Timing;Image sensors;Modeling;Continuum robots;Interpolation;Estimation;Trajectory;Shape;Probability and Statistical Methods;Flexible Robots;Dynamics;State Estimation},
  doi={10.1109/TRO.2026.3756231}}
```

</details>

---

### 📕 [2] A Sliding-Window Filter for Online Continuous-Time Continuum Robot State Estimation

**Spencer Teetaert, Sven Lilge, Jessica Burgner-Kahrs, and Timothy D. Barfoot (2025)**

❓ This work extends the project to enable online estimation. It introduces both the filter and sliding window filter, as well as state marginalization. 

<p align="center">
<img src="docs/images/paper2_sliding_window.png" alt="Sliding-window filter over past and future states" width="500" height="auto" />
</p>

🔗 [https://arxiv.org/abs/2510.26623](https://arxiv.org/abs/2510.26623)

<details>
<summary>Abstract</summary>
Stochastic state estimation methods for continuum robots (CRs) often struggle to balance accuracy and computational efficiency. While several recent works have explored sliding-window formulations for CRs, these methods are limited to simplified, discrete-time approximations and do not provide stochastic representations. In contrast, current stochastic filter methods must run at the speed of measurements, limiting their full potential. Recent works in continuous-time estimation techniques for CRs show a principled approach to addressing this runtime constraint, but are currently restricted to offline operation. In this work, we present a sliding-window filter (SWF) for continuous-time state estimation of CRs that improves upon the accuracy of a filter approach while enabling continuous-time methods to operate online, all while running at faster-than-real-time speeds. This represents the first stochastic SWF specifically designed for CRs, providing a promising direction for future research in this area.
</details>
<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{Teetaert2026b,
  author={Teetaert, Spencer and Lilge, Sven and Burgner-Kahrs, Jessica and Barfoot, Timothy D.},
  booktitle={2026 IEEE 9th International Conference on Soft Robotics (RoboSoft)},
  title={A Sliding-Window Filter for Online Continuous-Time Continuum Robot State Estimation},
  year={2026},
  volume={},
  number={},
  pages={239-246},
  keywords={Timing;Windows;Filters;Filtering;Measurement;Printing;Estimation;Modeling;State estimation;Robots},
  doi={10.1109/RoboSoft67810.2026.11522922}
}
```

</details>

---

### 📕 [3] Continuum Robot Localization using Distributed Time-of-Flight Sensors

**Spencer Teetaert, Giammarco Caroleo, Marco Pontin, Sven Lilge, Jessica Burgner-Kahrs, Timothy D. Barfoot, and Perla Maiolino (2026)**

❓ This work introduces time-of-flight factors to the framework, enabling real-time localization of continuum robots.

<p align="center">
<img src="docs/images/paper3_tof_localization.png" alt="Continuum robot with distributed time-of-flight sensors localizing in a cluttered scene" width="500" height="auto" />
</p>

🔗 [https://arxiv.org/abs/2602.07209](https://arxiv.org/abs/2602.07209)

<details>
<summary>Abstract</summary>
Localization and mapping of an environment are crucial tasks for any robot operating in unstructured environments. Time-of-flight (ToF) sensors (e.g.,~lidar) have proven useful in mobile robotics, where high-resolution sensors can be used for simultaneous localization and mapping. In soft and continuum robotics, however, these high-resolution sensors are too large for practical use. This, combined with the deformable nature of such robots, has resulted in continuum robot (CR) localization and mapping in unstructured environments being a largely untouched area. In this work, we present a localization technique for CRs that relies on small, low-resolution ToF sensors distributed along the length of the robot. By fusing measurement information with a robot shape prior, we show that accurate localization is possible despite each sensor experiencing frequent degenerate scenarios. We achieve an average localization error of 2.5cm in position and 7.2° in rotation across all experimental conditions with a 53cm long robot. We demonstrate that the results are repeated across multiple environments, in both simulation and real-world experiments, and study robustness in the estimation to deviations in the prior map.
</details>
<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{Teetaert2026c,
  author    = {Spencer Teetaert and Giammarco Caroleo and Marco Pontin and Sven Lilge and Jessica Burgner-Kahrs and Timothy Barfoot and Perla Maiolino},
  title     = {{Continuum Robot Localization using Distributed Time-of-Flight Sensors}},
  booktitle = {Proceedings of Robotics: Science and Systems},
  year      = {2026},
  address   = {Sydney, Australia},
  month     = {July},
  doi       = {10.15607/RSS.2026.XXII.050},
  link      = {https://www.roboticsproceedings.org/rss22/p050.html}
}
```

</details>

<br>

## Contact

This project is maintained by Spencer Teetaert  
Affiliation: [Autonomous Space Robotics Lab](http://asrl.utias.utoronto.ca/) and [Continuum Robotics Lab](https://crl.utm.utoronto.ca/), University of Toronto 

- Email: spencer.teetaert@robotics.utias.utoronto.ca
- Website: https://spencerteetaert.github.io/

Bug reports and feature requests should be submitted through GitHub Issues.

<br>

## Acknowledgements 

This project would not be possible without the support of many collaborators, open-source projects, and funding agencies, including:
* The Natural Sciences and Engineering Research Council of Canada (NSERC)
* My co-authors and collaborators, especially Sven Lilge, whose [project](https://github.com/SvenLilge/Continuum-MultiRobot-Estimation) provides the foundation for this work. 
* My colleagues from both CRL and ASRL who have provided feedback and support
* All the projects used in this work that are supported by the open-source community ([Eigen](https://libeigen.gitlab.io/), [VTK](https://vtk.org/), [GTSAM](https://gtsam.org/))

<br>

## License 

This project is freely distributed under the MIT license. Please refer to <a href="LICENSE">LICENSE</a> for more information.
