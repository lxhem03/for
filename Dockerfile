FROM python:3.11-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 MODEL_DIR=/srv/models PIP_NO_CACHE_DIR=1 NUMBA_CACHE_DIR=/tmp
COPY requirements.txt .
RUN pip install -r requirements.txt
# Model weights (~620 MB) are fetched at build time; they are too big for GitHub
COPY app/download_models.py app/
RUN python app/download_models.py
COPY . .
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
