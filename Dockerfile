# Dockerfile for MediScan AI Backend
# Use a slim Python image to keep container size manageable

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy only backend files + model + assets
COPY backend/ ./backend/
COPY assets/ ./assets/

# Install dependencies
RUN pip install --no-cache-dir \
    fastapi==0.136.0 \
    uvicorn==0.45.0 \
    python-multipart==0.0.26 \
    pydantic==2.13.3 \
    pillow==12.2.0 \
    numpy==2.4.4 \
    tensorflow==2.21.0 \
    h5py==3.14.0

# Suppress TF noise
ENV TF_CPP_MIN_LOG_LEVEL=3
ENV TF_ENABLE_ONEDNN_OPTS=0
ENV PYTHONPATH=/app

# Expose port
EXPOSE 8000

# Start server
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
