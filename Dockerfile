FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
COPY --from=ghcr.io/astral-sh/uv:0.11.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY benchmarks/__init__.py ./benchmarks/__init__.py
COPY fixtures ./fixtures
COPY config ./config
COPY web ./web
RUN uv sync --frozen --no-dev && useradd --create-home --uid 10001 app && mkdir -p /app/runs /app/data && chown -R app /app/runs /app/data
USER app
EXPOSE 8000
CMD ["bi", "serve"]
