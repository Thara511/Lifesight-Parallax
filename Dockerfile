FROM python:3.12-slim

# System deps quadprog wants a C/C++ toolchain to build the wheel.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for better layer caching.
COPY requirements.txt pyproject.toml ./
COPY lifex/ lifex/
RUN pip install --no-cache-dir -e . && pip install --no-cache-dir -r requirements.txt

# Copy the web app last so code changes don't bust the dep cache.
COPY web/ web/

ENV PORT=8080
EXPOSE 8080

WORKDIR /app/web
CMD gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 600
