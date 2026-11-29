# Educational image for the RL options bot. Not a production broker client.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src

COPY requirements.txt /app/requirements.txt
# CPU torch is large; compose can override. For a small VM we install CPU wheels.
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md /app/
COPY config /app/config
COPY src /app/src
COPY scripts /app/scripts
COPY data/fixtures /app/data/fixtures
RUN mkdir -p /app/data/cache /app/models /app/results /app/logs

CMD ["python", "scripts/paper_trade.py"]
