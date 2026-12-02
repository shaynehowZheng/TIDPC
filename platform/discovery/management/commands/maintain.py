import time
from django.core.management import call_command
from django.core.management.base import BaseCommand
from discovery.worker import recover_stale,cleanup_expired
class Command(BaseCommand):
    help='Run independent retention and recovery maintenance.'
    def handle(self,*args,**options):
        iteration=0
        while True:
            recover_stale()
            if iteration%60==0: cleanup_expired()
            if iteration%1440==0: call_command('clearsessions')
            iteration+=1
            time.sleep(60)
