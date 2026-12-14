FROM python:3.12-slim
WORKDIR /app

# Najpierw same zależności, żeby zmiana w kodzie nie wymuszała ich ponownej instalacji
COPY requirements.txt .
RUN pip install --no-cache-dir uv && uv pip install --system --no-cache -r requirements.txt

COPY data_prep.py train.py evaluate.py .env.example ./
CMD ["python", "train.py"]
