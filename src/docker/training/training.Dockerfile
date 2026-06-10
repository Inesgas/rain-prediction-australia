FROM python:3.12

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Kopiere setup.py für die Paketregistrierung und die spezifischen Trainings-Requirements
COPY setup.py ./
COPY src/docker/training/requirements_training.txt ./requirements_training.txt

# Kopiere den gesamten Quellcode für die Konfigurations- und Pfad-Imports
COPY src ./src

# Installiere die dedizierten Trainings-Bibliotheken und binde das Projekt ein
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements_training.txt \
    && python -m pip install --no-cache-dir -e .

# Der Startbefehl führt genau dein Skript aus
CMD ["python", "src/docker/training/training_script.py"]
