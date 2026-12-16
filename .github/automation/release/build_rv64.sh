#! /bin/bash

# *******************************************************************************
# Copyright 2026 Institute of Software, Chinese Academy of Sciences
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# *******************************************************************************

# Run inside the RV64 release container from the oneDNN source directory.
set -euo pipefail

if [ $# -ne 1 ] || [ -z "$1" ]; then
    echo "Usage: $0 <install-dir>" >&2
    exit 1
fi

if [ ! -f /.dockerenv ]; then
    echo "This script must be run inside Docker." >&2
    exit 1
fi

# The minimal Ubuntu image needs a CA bundle to access the HTTPS snapshot.
install -D -m 0644 /tmp/runner-ca.crt /etc/ssl/certs/ca-certificates.crt

# APT's --snapshot option also fetches indexes from the live mirrors.
cat > /etc/apt/sources.list.d/ubuntu.sources <<EOF
Types: deb
URIs: https://snapshot.ubuntu.com/ubuntu/$APT_SNAPSHOT/
Suites: noble noble-updates noble-security
Components: main universe
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF

apt-get update --error-on=any
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates cmake g++ git "ninja-build=$NINJA_PACKAGE_VERSION" \
    "gcc-14-riscv64-linux-gnu=$GCC_PACKAGE_VERSION" \
    "g++-14-riscv64-linux-gnu=$GCC_PACKAGE_VERSION"

riscv64-linux-gnu-gcc-14 --version
riscv64-linux-gnu-g++-14 --version
riscv64-linux-gnu-ld --version
cmake --version
ninja --version
dpkg-query --show --showformat='${binary:Package}=${Version}\n' \
  gcc-14-riscv64-linux-gnu g++-14-riscv64-linux-gnu \
  binutils-common binutils-riscv64-linux-gnu ninja-build \
  libc6-riscv64-cross libc6-dev-riscv64-cross \
  linux-libc-dev-riscv64-cross \
  libgcc-s1-riscv64-cross libgcc-14-dev-riscv64-cross \
  libstdc++6-riscv64-cross libstdc++-14-dev-riscv64-cross \
  libgomp1-riscv64-cross

# The checkout belongs to the runner user.
git config --global --add safe.directory "$PWD"
exec "$(dirname "$0")/build.sh" "$1"
