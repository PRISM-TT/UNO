# Build once, publish, and approve the resulting linux/amd64 repository digest.
# Pin PYTHON_BASE to a repository digest for repeatable organizer rebuilds.
ARG PYTHON_BASE=python:3.11-slim
FROM ${PYTHON_BASE}
ARG TORCH_VERSION=2.7.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}" \
    && mkdir -p /opt/uno-runtime \
    && pip freeze > /opt/uno-runtime/requirements.frozen.txt
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 HOME=/tmp
WORKDIR /app
