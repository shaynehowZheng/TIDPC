"""Create private Compose settings without printing secrets."""
import argparse
import ipaddress
import os
from pathlib import Path
import secrets
parser=argparse.ArgumentParser()
parser.add_argument('public_ip')
parser.add_argument('--port',type=int,default=80)
args=parser.parse_args()
ip=ipaddress.ip_address(args.public_ip)
if ip.version!=4: parser.error('This IP-only configuration currently expects IPv4.')
if not 1<=args.port<=65535: parser.error('Port must be between 1 and 65535.')
root=Path(__file__).resolve().parents[1]
content=(f'TIDPC_ALLOWED_HOSTS={ip},127.0.0.1,localhost\nTIDPC_PORT={args.port}\n'
         f'TIDPC_SECRET_KEY={secrets.token_urlsafe(48)}\nPOSTGRES_PASSWORD={secrets.token_urlsafe(36)}\n'
         'TIDPC_JOB_TIMEOUT=3600\n')
try:
    descriptor=os.open(root/'.env',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
except FileExistsError:
    parser.error('.env already exists; edit the IP/port there without regenerating database credentials.')
with os.fdopen(descriptor,'w',encoding='utf-8') as stream: stream.write(content)
print('Created .env. Keep it private and preserve it across restarts.')
