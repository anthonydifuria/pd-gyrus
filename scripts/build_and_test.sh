#!/bin/bash
# Configure, build and test the project with one command.
#
# Usage: scripts/build_and_test.sh [extra CMake configure arguments]
# Example: scripts/build_and_test.sh -DCMAKE_BUILD_TYPE=Debug

set -euo pipefail

# Work from the project root so the script can be started from any directory.
cd "$(dirname "$0")/.."

echo "⚙️  Configuring..."
cmake -B build -S . "$@"

echo "🔨 Building..."
cmake --build build

echo "✅ Build successful"

echo "🧪 Running tests..."
ctest --test-dir build --output-on-failure

echo "✅ All tests passed"
