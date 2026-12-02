from django.core.management.base import BaseCommand
from discovery.worker import calculate
class Command(BaseCommand):
    def add_arguments(self,parser):
        parser.add_argument('job')
        parser.add_argument('attempt')
    def handle(self,*args,**options): calculate(options['job'],options['attempt'])
