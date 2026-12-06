FROM python:3.12-slim-bookworm

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY . .

EXPOSE 80
CMD ["python", "app.py"]
