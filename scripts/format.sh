#!/bin/bash
# Format the C++ sources of the project with clang-format.
#
# Usage:
#   scripts/format.sh           Reformat the files in place.
#   scripts/format.sh --check   Only check the formatting and fail if a file needs changes
#                               (this is the same check the CI runs).

set -euo pipefail

# Work from the project root so that the relative paths below are always valid.
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--check" ]; then
    find core tests externals \( -name '*.cpp' -o -name '*.h' \) -print0 |
        xargs -0 clang-format --dry-run --Werror
    echo "Code formatting is correct"
else
    find core tests externals \( -name '*.cpp' -o -name '*.h' \) -print0 |
        xargs -0 clang-format -i
    echo "Code formatted successfully"
fi
