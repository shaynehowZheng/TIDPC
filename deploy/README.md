# Ubuntu 20.04 deployment over a public IPv4 address

This configuration runs Nginx, Gunicorn, PostgreSQL, one serial analysis worker and an independent maintenance process. The host needs Docker Engine and Docker Compose v2 (`docker compose`); host conda is not required. Server verification is performed by the operator.

## First startup

Copy the project to `~/KG`, including:

- `pyproject.toml`, `README_TIDPC.md` and `src/tidpc/`.
- `platform/`, including example data, migrations, templates and static assets.
- `deploy/`, `compose.yaml` and `.dockerignore`.
- `datasets/nodes.parquet` and `datasets/edges.parquet`.

The Docker image excludes graph files, research data, historical results, secrets, uploads and the legacy web app. The graph is mounted read-only. Streaming loading retains only the selected disease associations for web jobs; local peak RSS for one example analysis was approximately 773 MiB. Compose applies service memory limits and runs one analysis at a time. See [8 GB memory guidance](../docs/MEMORY_8GB.md) for measurement boundaries.

Run from the repository root, replacing the example address with your public IP:

~~~bash
cd ~/KG
docker --version
docker compose version
python3 deploy/setup_env.py 121.41.176.252
docker compose config --quiet
docker compose up -d --build
docker compose logs -f initialize
~~~

The setup script uses only the Python standard library and works with Ubuntu's system Python. It creates a private `.env` containing the address, port and random secrets, refusing to overwrite an existing file. App containers use Python 3.10. Initialization runs migrations, collects static files and prepares the disease catalog before web and worker startup.

Check services and create an administrator:

~~~bash
docker compose ps -a
docker compose exec web python platform/manage.py createsuperuser
~~~

Visit `http://YOUR_PUBLIC_IP/` and `http://YOUR_PUBLIC_IP/admin/`. Allow inbound TCP 80 in the cloud security group and host firewall. If UFW is enabled, use `sudo ufw allow 80/tcp`. PostgreSQL and Gunicorn ports are not published.

If port 80 is occupied, use `python3 deploy/setup_env.py 121.41.176.252 --port 8080` for initial setup, open that port and visit `http://YOUR_PUBLIC_IP:8080/`.

This requested IP/HTTP setup does not encrypt login or upload traffic with TLS. Keep DEBUG=0; HTTP session cookies are explicitly configured. Do not use DEBUG=1 as a deployment workaround. Enabling TLS later requires updating both the proxy and TIDPC_HTTPS.

## Operations and acceptance checks

~~~bash
docker compose logs --tail=100 web worker maintenance nginx
docker compose exec web python platform/manage.py check
docker compose exec web python platform/manage.py cleanup_files
docker compose restart worker
~~~

Browser checks:

1. Download example.csv, upload it and select hepatocellular carcinoma.
2. Confirm Gene Symbol, log2_FC, log10_p and log10_adjp and their detected representations.
3. Keep the default exclusion of rows without a gene symbol if appropriate. If duplicates are detected on Run analysis, inspect the original rows and confirm Max, Median or Mean.
4. Wait for completion, download ranking and parameters, and inspect the audit in admin.
5. Search cancer: an exact match should appear first.
6. Check that another browser session cannot access the private task.
7. Check that search and validation returns preserve scroll position.

`/health/` checks the database and catalog. For tasks stuck in queued, inspect worker logs. For HTTP 502, inspect web and initialize. For HTTP 403, check the address, .env and HTTPS configuration.

Uploads are limited to 50 MB; the proxy allows 55 MB. Default job timeout is 3600 seconds. Change TIDPC_JOB_TIMEOUT in .env and run `docker compose up -d`. Keep one analysis worker to avoid multiplying graph memory.

## Update, restart and persistence

Wait for running tasks to finish, then:

~~~bash
docker compose build
docker compose stop worker maintenance web nginx
docker compose run --rm initialize
docker compose up -d
~~~

Interrupted jobs are marked interrupted after recovery and can be resubmitted. Services use restart: unless-stopped. Closing SSH does not stop containers started with `up -d`.

The database volume stores accounts, task metadata and audit records. The runtime volume stores private inputs and outputs. The static volume contains public CSS/JS only; Nginx never mounts runtime.

Maintenance recovers stale jobs each minute and removes files hourly once 30 days have elapsed since terminal status. Metadata remain. Keep maintenance running. Do not use `docker compose down -v`, which deletes database and private file volumes.

Back up long-term metadata:

~~~bash
mkdir -p backups
docker compose exec -T db pg_dump -U tidpc tidpc > backups/tidpc-metadata.sql
~~~

Preserve .env securely. Input/output files are not automatically backed up, to avoid bypassing their retention period. After deployment verification, record versions and image details:

~~~bash
docker compose exec -T web python -m pip freeze > backups/deployed-requirements.txt
docker image inspect tidpc-platform:local > backups/deployed-image.json
~~~

Code updates do not require new database credentials. Existing SQLite records are not automatically transferred to PostgreSQL; preserve the old runtime and verify any migration separately.
