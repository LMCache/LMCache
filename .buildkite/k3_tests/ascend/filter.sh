#!/usr/bin/env bash
# Device-specific trigger condition and path rules for the Ascend NPU pipeline.
# The common path filter reads this file to keep trigger metadata colocated
# with the device-specific pipeline configuration.
FILTER_DEVICE="ascend"
FILTER_TRIGGER_CONDITION='(build.pull_request.labels includes "npu" || build.pull_request.labels includes "full") && build.pull_request.draft != true'

_path_filter_ascend_should_skip() {
    local changed_file="$1"

    case "$changed_file" in
        .buildkite/k3_tests/ascend/*)
            return 1
            ;;
        .buildkite/k3_tests/*/*)
            return 0
            ;;
        tests/v1/platform/base/*|tests/v1/platform/devices/npu/*)
            return 1
            ;;
        lmcache/v1/platform/base/*)
            return 1
            ;;
        lmcache/v1/platform/devices/__init__.py|lmcache/v1/platform/devices/npu/*)
            return 1
            ;;
        tests/v1/platform/*|lmcache/v1/platform/*)
            # Direct files at either platform root are shared changes; nested
            # non-NPU platform paths are not relevant to this pipeline.
            if [[ "$changed_file" == tests/v1/platform/*/* || "$changed_file" == lmcache/v1/platform/*/* ]]; then
                return 0
            fi
            return 1
            ;;
        examples/*)
            # Example-only changes are not relevant to the Ascend pipeline.
            return 0
            ;;
        csrc/ascend/*|setup_extensions/build_profiles/ascend.py|tests/test_build_profiles_ascend.py)
            return 1
            ;;
        tests/v1/multiprocess/*)
            return 1
            ;;
        tests/*)
            # Unrelated unit/e2e tests not executed by this lane.
            return 0
            ;;
    esac

    return 1
}
