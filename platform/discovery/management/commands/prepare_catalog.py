from django.conf import settings
from django.core.management.base import BaseCommand
from tidpc.resources import write_disease_catalog
class Command(BaseCommand):
    def handle(self,*args,**options): self.stdout.write(str(write_disease_catalog(settings.TIDPC_NODES,settings.TIDPC_CATALOG))+' diseases')
