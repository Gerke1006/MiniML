FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY miniml ./miniml
RUN pip install --no-cache-dir . fastapi uvicorn scikit-learn

COPY webapp ./webapp

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "python -m uvicorn webapp.server:app --host 0.0.0.0 --port ${PORT}"]
