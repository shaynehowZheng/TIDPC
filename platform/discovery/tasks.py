from celery import shared_task
from datetime import timedelta
from django.db.models import Q
from django.utils import timezone
from .models import Job
from .worker import execute_job,cleanup_expired,recover_stale
@shared_task
def analyze(pk): execute_job(pk)
@shared_task
def dispatch():
    cutoff=timezone.now()-timedelta(seconds=60)
    pending=Job.objects.filter(status='queued',cancel_requested=False).filter(Q(last_dispatch__isnull=True)|Q(last_dispatch__lt=cutoff))
    for pk in list(pending.values_list('pk',flat=True)[:100]):
        analyze.delay(str(pk))
        Job.objects.filter(pk=pk,status='queued').update(last_dispatch=timezone.now())
@shared_task
def cleanup(): return cleanup_expired()
@shared_task
def recover(): recover_stale()
