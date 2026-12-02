FROM python:3.10-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app/platform
WORKDIR /app
COPY pyproject.toml README_TIDPC.md ./
COPY src/tidpc ./src/tidpc
RUN python -m pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ ".[web]"
COPY platform ./platform
COPY deploy ./deploy
RUN groupadd --gid 10001 tidpc && useradd --uid 10001 --gid tidpc --no-create-home tidpc && mkdir -p /var/lib/tidpc /var/www/tidpc-static && chown -R tidpc:tidpc /var/lib/tidpc /var/www/tidpc-static
USER tidpc
CMD ["gunicorn","--bind","0.0.0.0:8000","--workers","1","--threads","2","--max-requests","64","--max-requests-jitter","16","--timeout","180","--access-logfile","-","--error-logfile","-","tidpc_site.wsgi:application"]
