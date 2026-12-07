#!/usr/bin/env bash
# Shared GLib for the existing RuaHarness simulator's OpenCV on minimal cloud images.
set -euo pipefail
source "$(dirname "$0")/../common.sh"
require_tools curl getent sha256sum
install_conda_prefix "$ENVS/rua-harness-host" "$INSTALL_DIR/rua_harness_host/versions.txt"
