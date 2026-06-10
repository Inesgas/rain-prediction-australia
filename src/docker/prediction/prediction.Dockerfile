FROM python:3.12-slim

# Prevent Python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Copy the specialized API requirements
COPY src/docker/prediction/requirements_api.txt ./requirements.txt

# Install dependencies (FastAPI can be removed from requirements_api.txt later)
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# Copy the complete source code and models directory needed for initialization
COPY src/ /app/src/
COPY models/ /app/models/

EXPOSE 8000

# Start the native Python script using the standard module flag
CMD ["python", "-m", "src.docker.prediction.prediction_api", "--host", "0.0.0.0", "--port", "8000"]
