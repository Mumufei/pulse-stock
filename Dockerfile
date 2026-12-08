# Build the Vite frontend, then serve it and FastAPI from one CloudRun service.
FROM node:20-alpine AS frontend-build
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=9000
WORKDIR /app/backend
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
RUN mkdir -p ./app
COPY backend/app/__init__.py ./app/__init__.py
COPY backend/app/main.py ./app/main.py
COPY backend/app/intel.py ./app/intel.py
COPY backend/app/intel_store.py ./app/intel_store.py
COPY --from=frontend-build /src/frontend/dist /app/frontend/dist
EXPOSE 9000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-9000}"]
