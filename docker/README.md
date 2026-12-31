# Replication notes (OpenSourceRoboticsRepos, not written by the authors)

`Dockerfile` (repository root) builds GTSAM 4.3.0, spacetime and the paper's runner without `-march=native` (`--build-arg MARCH_NATIVE=ON` adds it); the final stage
holds only the paper folder, the runner and Python. ROS 2 and the Python bindings are not built.

| File | Purpose |
|---|---|
| `demo.py` | default command: `run_all.sh` with the shipped factor type (`wnoa`) and with `legacy`, compared with the paper; `--runtime` adds Fig. 13 |
| `evaluate.py` | own SE(3), MAE/RMSE/NEES, coverage and Fig. 14 code (does not import the authors' scripts) |
| `dense_check.py` | own dense Gauss-Newton solution of a small problem, compared with the runner |
| `paper_tables.json` | Tables V and VI as printed in arXiv 2510.01381v2 |

```bash
IMAGE=stcontinuum:demo
docker build -t $IMAGE .
docker run --rm --init $IMAGE                                        # demo
docker run --rm --init $IMAGE python3 /opt/docker/demo.py --runtime  # with the 64 runs of Fig. 13
docker run --rm --init $IMAGE python3 /opt/docker/dense_check.py
```
