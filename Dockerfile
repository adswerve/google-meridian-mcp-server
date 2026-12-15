FROM python:3.13-slim

# Debian's security fixes reach the archive before the python:3.13-slim tag is rebuilt, so the
# image upgrades its installed packages at build time (e.g., libzstd1 CVE-2026-124851 shipped in
# the base). No new packages are installed, and the package lists are removed afterwards.
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MCP_TRANSPORT=streamable-http \
    MCP_HOST=0.0.0.0 \
    MERIDIAN_ENABLE_JAX_X64=true \
    JAX_COMPILATION_CACHE_DIR=/tmp/jax-cache \
    JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0

WORKDIR /app

COPY pyproject.toml README.md ./
COPY LICENSE NOTICE ./
COPY src ./src

RUN python -m pip install --upgrade pip \
    && python -m pip install . \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["python", "-m", "google_meridian_mcp_server.server"]