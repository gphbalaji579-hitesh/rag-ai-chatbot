FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home appuser
COPY rag rag
COPY static static
COPY examples examples
RUN mkdir /app/data && chown appuser /app/data
USER appuser
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "rag.main:app", "--host", "0.0.0.0", "--port", "8000"]
