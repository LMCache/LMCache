#!/usr/bin/env bash
# Device-specific trigger condition and path rules for the MUSA pipeline.

FILTER_DEVICE="musa"
FILTER_TRIGGER_CONDITION='build.pull_request.labels includes "musa" || build.pull_request.labels includes "full"'

_path_filter_musa_should_skip() {
    local changed_file="$1"

    case "$changed_file" in
        .buildkite/k3_tests/musa/*)
            return 1
            ;;
        .buildkite/k3_tests/multiprocess/run.sh|.buildkite/k3_tests/multiprocess/scripts/*)
            return 1
            ;;
        .buildkite/k3_tests/*/*)
            return 0
            ;;
        tests/v1/platform/base/*|tests/v1/platform/devices/musa/*)
            return 1
            ;;
        lmcache/v1/platform/base/*)
            return 1
            ;;
        lmcache/v1/platform/devices/__init__.py|lmcache/v1/platform/devices/musa/*)
            return 1
            ;;
        tests/v1/platform/*|lmcache/v1/platform/*)
            if [[ "$changed_file" == tests/v1/platform/*/* \
                    || "$changed_file" == lmcache/v1/platform/*/* ]]; then
                return 0
            fi
            return 1
            ;;
        examples/*)
            return 0
            ;;
        tests/*|lmcache/*)
            return 1
            ;;
    esac

    return 1
}
