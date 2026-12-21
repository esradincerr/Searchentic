# Searchentic - Streamlit dashboard image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATABASE_URL=sqlite:////app/data/researchai.db \
    REPORTS_DIR=/app/reports

WORKDIR /app

# Step 1: dependencies first, so code changes do not invalidate this layer
COPY requirements.txt .
RUN pip install -r requirements.txt

# Step 2: application code (secrets, databases and venvs are excluded by .dockerignore)
COPY . .

# Step 3: run as an unprivileged user; database, preferences and reports live on volumes
RUN useradd --create-home --uid 10001 researchai \
    && mkdir -p /app/data /app/reports \
    && chown -R researchai:researchai /app/data /app/reports
USER researchai

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).status == 200 else 1)"

# Inside the container Streamlit must listen on all interfaces; docker-compose publishes it on localhost only
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
