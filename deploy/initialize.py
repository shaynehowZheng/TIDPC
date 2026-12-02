"""Initialize database, static assets and the disease catalog before web and worker startup."""
import os
os.environ.setdefault('DJANGO_SETTINGS_MODULE','tidpc_site.settings')
import django
django.setup()
from django.core.management import call_command
from django.conf import settings
from tidpc.resources import sha256
import json
call_command('migrate',interactive=False)
call_command('collectstatic',interactive=False)
if not settings.TIDPC_NODES.is_file() or not settings.TIDPC_EDGES.is_file():
    raise SystemExit('Mount datasets/nodes.parquet and datasets/edges.parquet before startup.')
current={}
if settings.TIDPC_CATALOG.is_file():
    current=json.loads(settings.TIDPC_CATALOG.read_text(encoding='utf-8'))
if current.get('nodes_sha256')!=sha256(settings.TIDPC_NODES):
    call_command('prepare_catalog')
