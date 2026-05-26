FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV, FFmpeg, and CUDA support
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY requirements/ ./requirements/

# Install base dependencies
RUN pip install --no-cache-dir -r requirements/base.txt

# Copy project files
COPY . .

# Install the project in development mode
RUN pip install -e .

# Default command (can be overridden)
CMD ["ai-studio", "--help"]