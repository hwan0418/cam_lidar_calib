#!/usr/bin/env bash
# deps_install.sh — install the only non-apt dependency of the extrinsic tuner.
#
# Iridescence goes under <repo>/.deps, NOT /opt: the ade container is recreated
# often and /opt is not persisted, while the repo is a host bind mount. So this
# survives a recreate and you only ever run it once.
#
# The tuner deliberately does not depend on glim / GTSAM / gtsam_points / PCL,
# so this takes minutes instead of the half hour glim_deps_install.sh needs.

set -euo pipefail
JOBS="$(nproc)"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${TUNER_DEPS_PREFIX:-${REPO_ROOT}/.deps/iridescence}"
WORK="${TUNER_DEPS_WORKDIR:-/tmp/cam_tuner_deps}"
mkdir -p "${WORK}"

echo "==> apt dependencies"
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends \
    build-essential cmake git \
    libsqlite3-dev nlohmann-json3-dev \
    libeigen3-dev libspdlog-dev libfmt-dev libboost-program-options-dev \
    libglm-dev libglfw3-dev libpng-dev libjpeg-dev libgl1-mesa-dev libglu1-mesa-dev

if [ -f "${PREFIX}/lib/libiridescence.so" ]; then
    echo "==> Iridescence already at ${PREFIX} (nothing to do)"
    exit 0
fi

echo "==> Building Iridescence to ${PREFIX}"
cd "${WORK}"
# v1.0.3 고정: 시스템 v1.0.1 에는 use_perspective_projection_control 이 없다.
IRIDESCENCE_TAG=v1.0.3
[ -d iridescence ] || git clone --recursive https://github.com/koide3/iridescence.git
cd iridescence
git fetch --tags
git checkout "${IRIDESCENCE_TAG}"
git submodule update --init --recursive
# CMAKE_POLICY_VERSION_MINIMUM: cmake 4 가 Ubuntu 20.04 glm config(cmake<3.5) 를 거부함
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${PREFIX}" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build -j"${JOBS}"
cmake --install build          # no sudo: PREFIX is inside the repo

echo "==> done. Iridescence is persisted at ${PREFIX}"
echo "    Build:  ./niftune --build"
