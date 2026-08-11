FROM python:3.11-slim

WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -e ".[serve]"

# Default: run the offline end-to-end benchmark and emit artifacts/report.html.
# Override the command to serve the gateway:  docker run ... aegis gateway --host 0.0.0.0
CMD ["python", "-m", "aegis.cli", "bench", "--n", "300"]
