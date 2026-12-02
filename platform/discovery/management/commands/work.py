import time
from django.core.management.base import BaseCommand
from discovery.models import Job
from discovery.worker import execute_job,recover_stale,cleanup_expired
class Command(BaseCommand):
    help='Run a supervised database worker; production may use Celery.'
    def add_arguments(self,parser):
        parser.add_argument('--once',action='store_true')
        parser.add_argument('--no-maintenance',action='store_true')
    def handle(self,*args,**options):
        while True:
            if not options['no_maintenance']:
                recover_stale()
                cleanup_expired()
            pk=Job.objects.filter(status='queued',cancel_requested=False).order_by('created').values_list('pk',flat=True).first()
            if pk:
                try: execute_job(pk)
                except Exception as exc: self.stderr.write(type(exc).__name__+': inspect task record')
            if options['once']: break
            time.sleep(2)
