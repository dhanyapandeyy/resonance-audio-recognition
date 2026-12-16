# ─────────────────────────────────────────────
#  Résonance — Dockerfile
#
#  What this does, line by line:
#  1. Start from an official Python 3.11 image (Linux inside)
#  2. Install system libraries needed for audio + GUI
#  3. Install Python dependencies
#  4. Copy our project code in
#  5. Define the command to run when the container starts
# ─────────────────────────────────────────────

# Step 1: Base image
# "python:3.11-slim" = a minimal Linux (Debian) with Python 3.11 pre-installed
FROM python:3.11-slim

# Step 2: Install system-level dependencies
# These are Linux packages (not Python packages) needed by:
#   - PyQt5         → needs libgl1, libglib2.0-0, libxcb libraries (GUI rendering)
#   - PyAudio/Qt    → needs libasound2, libpulse0 (audio on Linux)
#   - librosa       → needs libsndfile1 (reading audio files)
#   - General       → ffmpeg for MP3 decoding
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libxcb-xinerama0 \
    libxcb1 \
    libx11-6 \
    libxext6 \
    libxrender1 \
    libasound2 \
    libpulse0 \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Step 3: Set working directory inside the container
# All subsequent commands run from /app
WORKDIR /app

# Step 4: Copy and install Python dependencies first
# (Copied separately from code so Docker can cache this layer —
#  if only code changes, pip install doesn't re-run)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Step 5: Copy project code into the container
COPY . .

# Step 6: Create the data directory if it doesn't exist
RUN mkdir -p data

# Step 7: Environment variable for Qt to work without a real display
# "xcb" tells Qt which display backend to use on Linux
ENV QT_QPA_PLATFORM=xcb

# Step 8: Default command — run the app
CMD ["python3", "main.py"]
