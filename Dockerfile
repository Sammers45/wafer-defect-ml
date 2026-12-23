# One image for the API and the Streamlit app. The model is mounted, not baked in.
FROM python:3.11-slim

# xgboost needs OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
# The image runs on CPU, so swap in xgboost's CPU build: it saves about 460 MB of GPU libraries.
RUN sed -i 's/^xgboost==/xgboost-cpu==/' requirements.txt \
    && pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY reports/metrics ./reports/metrics
RUN pip install --no-cache-dir --no-deps . \
    && useradd --create-home wafer && mkdir -p models logs data && chown -R wafer /srv
USER wafer
ENV WAFER_ROOT=/srv
EXPOSE 8000 8501
CMD ["uvicorn", "wafer.serve:app", "--host", "0.0.0.0", "--port", "8000"]
