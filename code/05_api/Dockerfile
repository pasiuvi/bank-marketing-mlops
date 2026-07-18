# Question 1 - Task 6: Model Packaging and Containerization
#
# This packages the FastAPI prediction service, the trained Random Forest
# model, and all preprocessing artifacts into a single, portable container
# image. The same image can run identically on a laptop, on AWS App Runner,
# on AWS ECS/Fargate, or on Amazon SageMaker - "it works on my machine"
# stops being a problem because the whole environment travels with the code.

FROM python:3.11-slim

WORKDIR /app

# install dependencies first (separate layer so Docker can cache this step
# and rebuilds are fast when only the application code changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy the application code and the trained model artifacts
COPY main.py .
COPY models/ ./models/
COPY static/ ./static/

EXPOSE 8000

# a lightweight healthcheck so the cloud platform (AWS App Runner / ECS)
# knows whether this container is actually ready to serve traffic
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
