FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir -e ".[api]" uvicorn

# Train the live-session model at build time so the image is self-contained.
RUN python -m shoppers.benchmark --feature-sets live_session --out /tmp/reports

EXPOSE 8000
CMD ["uvicorn", "shoppers.api:app", "--host", "0.0.0.0", "--port", "8000"]
