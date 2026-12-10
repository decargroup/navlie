# OSRR replication image for navlie (IROS 2023, "navlie: A Python Package for State
# Estimation on Lie Groups"). CPU-only, headless (MPLBACKEND=Agg).
#
# Build:
#   docker build --progress=plain -t osrr/decargroup__navlie:demo .
# Run the full demo (pytest on 3 workers + all examples + paper Fig. 7/8 reproduction):
#   mkdir -p out && docker run --rm --cpus=3 --name osrr_navlie -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/out:/out" osrr/decargroup__navlie:demo
# Individual stages (DEMO_STAGES, space-separated subset of "tests examples paper"):
#   docker run --rm --cpus=3 -u "$(id -u):$(id -g)" -e HOME=/tmp -e DEMO_STAGES=paper -v "$PWD/out:/out" osrr/decargroup__navlie:demo
# Other env: PAPER_TRIALS [20] Monte-Carlo trials for the paper example, PYTEST_WORKERS [3].
# Output: logs, PNG figures and CSV/JSON numbers in /out; last line "[demo] RESULT: PASS|FAIL".
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
    LOKY_MAX_CPU_COUNT=3

RUN apt-get update && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*

# pymlg (Lie-group back end, has a pybind11 C++ extension -> needs build-essential) is
# installed from git "main" by setup.py: pin the commit.
ARG PYMLG_COMMIT=8e6dc5ea61327ddfc2c8c1d16f276ae829f22db8
RUN pip install "pymlg @ git+https://github.com/decargroup/pymlg@${PYMLG_COMMIT}"

WORKDIR /navlie
COPY . /navlie
# evo>=1.38 dropped PoseTrajectory3D._positions_xyz used by navlie/utils/alignment.py
# (2 failures in tests/unit/test_alignment.py): pin the release current at the repo commit (Apr 2026).
RUN pip install -e ".[test]" pytest-xdist "evo==1.36.3" && pip freeze > /navlie_pip_freeze.txt \
    && chmod a+w /navlie   # tests write files (test.pkl) to cwd also when run with -u $(id -u)

ENTRYPOINT ["bash", "/navlie/docker/run_demo.sh"]
