FROM python:3.11-slim

# Install system dependencies (FFmpeg is required)
# apt-get upgrade pulls Debian security fixes the base image has not picked up yet.
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends ffmpeg \
    ca-certificates \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Keep the base image's pip/setuptools/wheel current (setuptools vendors jaraco.context).
RUN pip install --no-cache-dir -U pip setuptools wheel

# Install CPU-only PyTorch (Save ~3GB)
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install Python dependencies
# Use lockfile if available (reproducible builds), otherwise fall back to requirements.txt
COPY requirements*.txt requirements*.lock* ./
RUN if [ -f requirements.lock ]; then \
    echo "Installing from requirements.lock (pinned versions)"; \
    pip install --no-cache-dir -r requirements.lock; \
  else \
    echo "Installing from requirements.txt (floating versions)"; \
    pip install --no-cache-dir -r requirements.txt; \
  fi

# Copy application code
COPY . .

# Create data directories
RUN mkdir -p /data/db /data/downloads /data/transcripts /data/models /public/feeds /public/audio /data/models/piper

# Run as an ordinary user. 1000 is the owner of the mounted /data on the usual single-user host;
# a /data owned by someone else needs `user:` in compose, or a chown of the folder.
RUN useradd --uid 1000 --create-home app && chown -R app:app /data /public
USER app

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
