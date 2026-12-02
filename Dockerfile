# Production image for the scoring API (model is loaded from models/, no training inside)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir pandas numpy pyarrow lightgbm fastapi uvicorn
COPY src/ src/
COPY api/ api/
COPY models/ models/
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
