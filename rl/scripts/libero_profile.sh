#!/usr/bin/env bash
# Source after setting RUA_HARNESS_BENCH=libero|libero_robotiq.
case "${RUA_HARNESS_BENCH:-libero}" in
  libero)
    export RUA_HARNESS_LIBERO_ROBOT=panda
    export RUA_HARNESS_LIBERO_CAMERA_CONFIG=native
    export RUA_HARNESS_LIBERO_CAMERA_VIEW=native
    export RUA_HARNESS_LIBERO_CAMERA_SEED=0
    export IMAGE_WIDTH=512 IMAGE_HEIGHT=512
    ;;
  libero_robotiq)
    export RUA_HARNESS_LIBERO_ROBOT=mixed
    export RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_CONFIG=${RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_CONFIG:-$RUA_HARNESS_ROOT/config/libero.fr3.cameras.json}
    export RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_VIEW=${RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_VIEW:-random}
    export RUA_HARNESS_LIBERO_ROBOTIQ_SEED=${RUA_HARNESS_LIBERO_ROBOTIQ_SEED:-0}
    if [[ $RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_CONFIG == native ]]; then
      echo 'libero_robotiq requires calibrated intrinsics and image sizes.' >&2
      return 2
    fi
    export RUA_HARNESS_LIBERO_CAMERA_CONFIG=$RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_CONFIG
    export RUA_HARNESS_LIBERO_CAMERA_VIEW=$RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_VIEW
    export RUA_HARNESS_LIBERO_CAMERA_SEED=$RUA_HARNESS_LIBERO_ROBOTIQ_SEED
    ;;
  *)
    echo 'Expected RUA_HARNESS_BENCH=libero or libero_robotiq' >&2
    return 2
    ;;
esac
