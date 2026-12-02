#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
export ASAN_OPTIONS=detect_leaks=1
export UBSAN_OPTIONS=halt_on_error=1
nice -n 10 clang -std=c99 -Wall -Wextra -Werror -g -fsanitize=address,undefined -fno-sanitize-recover=all -c "$root/core/fit2st_core.c" -o "$build/core.o"
nice -n 10 clang++ -std=c++17 -Wall -Wextra -Werror -g -fsanitize=address,undefined -fno-sanitize-recover=all -c "$root/ml/fit2st_ml.cpp" -o "$build/ml.o"
nice -n 10 clang++ -std=c++17 -Wall -Wextra -Werror -g -fsanitize=address,undefined -fno-sanitize-recover=all "$root/tests/kernel_test.cpp" "$build/core.o" "$build/ml.o" -o "$build/kernel_test"
nice -n 10 "$build/kernel_test"
