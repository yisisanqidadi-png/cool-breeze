# Minimal ModelScope Studio / container image for Cool Breeze (`demo_replay` mode)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    COOL_BREEZE_MODE=demo_replay \
    COOL_BREEZE_HOST=0.0.0.0 \
    COOL_BREEZE_PORT=7860

WORKDIR /app

RUN useradd --create-home --shell /bin/sh appuser

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md LICENSE app.py ./
COPY configs ./configs
COPY datasets ./datasets
COPY src ./src

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["python", "app.py"]
