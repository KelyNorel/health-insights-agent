# API image with the facts (default) and Claude backends. The Qwen backend needs torch: use requirements.txt instead.
FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
ENV HIA_BACKEND=facts \
    HIA_MEMORY_DB=/app/data/memory.db
EXPOSE 8000
# Data is not in the image: mount it, e.g.  docker run -v $PWD/data:/app/data -p 8000:8000 health-insights-agent
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
