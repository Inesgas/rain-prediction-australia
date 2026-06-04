FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt setup.py ./
COPY src ./src
COPY models/phase1_baseline ./models/phase1_baseline

RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip install --no-cache-dir -e .

EXPOSE 8000

CMD ["python", "-m", "src.docker.prediction.prediction_api", "--host", "0.0.0.0", "--port", "8000"]
