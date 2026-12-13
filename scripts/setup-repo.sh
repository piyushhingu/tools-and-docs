#!/bin/bash
# Setup script for tools-and-docs repository
# Run this after cloning to set up the environment

set -euo pipefail

echo "Setting up tools-and-docs repository..."

# Make all shell scripts executable
find tools -name "*.sh" -type f -exec chmod +x {} \;
find scripts -name "*.sh" -type f -exec chmod +x {} \;

echo "✓ Made scripts executable"

# Verify git is configured
if ! git config user.name >/dev/null 2>&1; then
    echo "⚠ Git user.name not set. Configure with:"
    echo "  git config --global user.name \"Your Name\""
fi

if ! git config user.email >/dev/null 2>&1; then
    echo "⚠ Git user.email not set. Configure with:"
    echo "  git config --global user.email \"you@example.com\""
fi

echo "✓ Setup complete!"
echo ""
echo "Try the example tool:"
echo "  ./tools/example-tool/example-tool.sh --name \"Your Name\""