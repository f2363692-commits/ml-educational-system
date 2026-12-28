# Production Deployment & Infrastructure Guide

## Architectural Topology
1. **Model Storage Tier:** Read-only serialized pipeline binaries (`.joblib`) with pre-computed SHA256 validation.
2. **API Application Tier:** High-throughput asynchronous FastAPI running behind Uvicorn / NGINX reverse proxy.
3. **Analytics Visualization Tier:** Multi-page Streamlit portal utilizing caching layers (`@st.cache_data`) for instantaneous reporting.

## Containerization & Environment Configuration
```dockerfile
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000 8501
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```
