from django.core.management.base import BaseCommand
from discovery.worker import cleanup_expired
class Command(BaseCommand):
    def handle(self,*args,**options): self.stdout.write(str(cleanup_expired()))
