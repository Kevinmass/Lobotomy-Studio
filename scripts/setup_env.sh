#!/usr/bin/env bash
# Setup script for AI Studio Local
# Usage: bash scripts/setup_env.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_DIR/.venv"

echo "🚀 Setting up AI Studio Local environment..."
echo ""

# Check Python version
echo "📋 Checking Python version..."
PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PYTHON_MAJOR=$(python3 -c 'import sys; print(sys.version_info.major)')

if [ "$PYTHON_MAJOR" -lt 3 ] || [ "$(echo "$PYTHON_VERSION" | cut -d. -f2)" -lt 11 ]; then
    echo "❌ Python 3.11+ is required. Found: $PYTHON_VERSION"
    exit 1
fi
echo "   ✅ Python $PYTHON_VERSION detected"

# Create virtual environment
if [ ! -d "$VENV_DIR" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
    echo "   ✅ Virtual environment created at $VENV_DIR"
else
    echo "   ⏭️  Virtual environment already exists"
fi

# Activate and install dependencies
echo "📚 Installing dependencies..."
source "$VENV_DIR/bin/activate"

# Install base dependencies
pip install --upgrade pip
pip install -r "$PROJECT_DIR/requirements/base.txt"
pip install -e "$PROJECT_DIR"

echo ""
echo "✅ AI Studio Local setup complete!"
echo ""
echo "To activate the environment:"
echo "   source $VENV_DIR/bin/activate"
echo ""
echo "To install GPU dependencies (optional):"
echo "   pip install -r $PROJECT_DIR/requirements/gpu.txt"
echo ""
echo "To install dev dependencies (optional):"
echo "   pip install -r $PROJECT_DIR/requirements/dev.txt"