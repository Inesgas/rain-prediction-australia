FROM python:3.12

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Systembibliotheken für ML-Berechnungen im Hintergrund installieren
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Nutze den exakten Pfad aus deinem Verzeichnisbaum für die Streamlit-Bibliotheken
COPY src/data_science/streamlit/requirements_streamlit.txt ./requirements_streamlit.txt
COPY setup.py ./

# Kopiere den Quellcode für die lokalen Modul-Imports
COPY src ./src

# Installiere exakt die Streamlit-Bibliotheken und das Projekt als editierbares Paket
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements_streamlit.txt \
    && python -m pip install --no-cache-dir -e .

EXPOSE 8501

CMD ["streamlit", "run", "src/data_science/streamlit/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
