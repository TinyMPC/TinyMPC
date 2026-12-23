# Replication image for TinyMPC / Conic-TinyMPC (ICRA 2026).
#
#   docker build -t tinympc:demo .
#   docker run --rm tinympc:demo                       # everything, about 5 min
#   docker run --rm tinympc:demo docker/run_demo.sh examples|table2|quality|memory|qemu|rawdata|posthoc
#
# CPU only. No microcontroller is needed: the authors' Teensy 4.1 programs
# are cross-compiled to measure their size, and QEMU counts instructions.
# Results are also written to $OUT_DIR (default: a new temporary directory).
FROM python:3.11-slim-bookworm

RUN apt-get -o Acquire::Retries=5 update \
 && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
      build-essential cmake git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN apt-get -o Acquire::Retries=5 update \
 && apt-get -o Acquire::Retries=5 install -y --no-install-recommends qemu-system-arm \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --retries 10 --timeout 60 \
      numpy==1.26.4 scipy==1.13.1 openpyxl==3.1.5
RUN pip install --no-cache-dir --retries 10 --timeout 60 \
      cvxpy-base==1.5.3 clarabel==0.9.0 ecos==2.0.14 scs==3.2.7 osqp==0.6.7.post3
RUN pip install --no-cache-dir --retries 10 --timeout 60 platformio==6.1.16

RUN useradd -m demo && mkdir -p /opt/platformio /opt/bench && chown demo /opt/platformio /opt/bench
ENV PLATFORMIO_CORE_DIR=/opt/platformio PLATFORMIO_SETTING_ENABLE_TELEMETRY=no
USER demo

# The authors' benchmark programs, problem data and raw measurements (paper Fig. 3, Table II)
RUN git init -q /opt/bench && cd /opt/bench \
 && git remote add origin https://github.com/RoboticExplorationLab/mcu-solver-benchmarks.git \
 && for i in 1 2 3 4 5; do git fetch -q --depth 1 origin dfa77a5c86e4c86226b928f02732f625b16e263b && break; sleep 5; done \
 && git checkout -q FETCH_HEAD

# Arm toolchains and Arduino cores of early 2024
RUN pio pkg install -g --platform teensy@4.18.0
RUN pio pkg install -g --tool platformio/framework-arduinoteensy@~1.158.0 \
 && pio pkg install -g --tool platformio/toolchain-gccarmnoneeabi-teensy@~1.110301.0

USER root
COPY . /opt/TinyMPC
RUN chown -R demo /opt/TinyMPC
USER demo
WORKDIR /opt/TinyMPC
CMD ["docker/run_demo.sh", "all"]
