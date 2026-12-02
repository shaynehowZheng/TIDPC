"""DB-backed job claiming and bounded subprocess execution."""
from datetime import timedelta
import json,os,shutil,subprocess,sys,time,uuid
from django.conf import settings
from django.db import transaction
from django.utils import timezone
from .models import Job,Upload,Event
from .storage import private_path,input_path
TERMINAL={'succeeded','failed','cancelled','timed_out','interrupted'}

def finish(pk,attempt,status,message='',**extra):
    now=timezone.now()
    query=Job.objects.filter(pk=pk,status__in=['queued','running'])
    if attempt is not None: query=query.filter(attempt=attempt)
    expiry=now+timedelta(days=settings.TIDPC_RETENTION_DAYS)
    with transaction.atomic():
        if not query.update(status=status,stage=message or status,finished=now,expires=expiry,**extra): return False
        job=Job.objects.get(pk=pk)
        Upload.objects.filter(pk=job.upload_id,expires__lt=expiry).update(expires=expiry)
        Event.objects.create(visitor=job.visitor,job=job,kind='analysis_'+status,details={'attempt':str(attempt)})
    return True

def execute_job(pk):
    token=uuid.uuid4()
    if not Job.objects.filter(pk=pk,status='queued',cancel_requested=False).update(status='running',attempt=token,started=timezone.now(),heartbeat=timezone.now(),stage='Starting analysis'): return False
    job=Job.objects.get(pk=pk)
    Event.objects.create(visitor=job.visitor,job=job,kind='worker_started',details={'attempt':str(token)})
    directory=private_path(f'jobs/{pk}/{token}')
    directory.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    env.update({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONIOENCODING':'utf-8'})
    process=None
    try:
        with (directory/'worker.log').open('w',encoding='utf-8') as log:
            process=subprocess.Popen([sys.executable,str(settings.BASE_DIR/'manage.py'),'analyze_job',str(pk),str(token)],stdout=log,stderr=log,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            started=time.monotonic()
            while process.poll() is None:
                state=Job.objects.filter(pk=pk,attempt=token).values('status','cancel_requested').first()
                cancelled=not state or state['status']!='running' or state['cancel_requested']
                timed_out=time.monotonic()-started>settings.TIDPC_JOB_TIMEOUT
                if cancelled or timed_out:
                    process.terminate()
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=5)
                    finish(pk,token,'cancelled' if cancelled else 'timed_out','Analysis cancelled' if cancelled else 'Analysis time limit reached',error_code='cancelled' if cancelled else 'timeout')
                    return False
                Job.objects.filter(pk=pk,status='running',attempt=token).update(heartbeat=timezone.now())
                time.sleep(1)
        job.refresh_from_db()
        if job.cancel_requested: return finish(pk,token,'cancelled','Analysis cancelled')
        result=directory/'result'
        if process.returncode!=0 or not (result/'manifest.json').is_file():
            error={'code':'worker_failed','message':'Analysis failed. Review the input and retry.'}
            if process.returncode in {-9,137}:
                error={'code':'worker_killed','message':'The analysis process was killed, possibly by a memory limit. The administrator should inspect worker/container memory and restart the worker if needed.'}
            if (directory/'error.json').exists(): error=json.loads((directory/'error.json').read_text(encoding='utf-8'))
            finish(pk,token,'failed',error['message'],error_code=error['code'],error_message=error['message'])
            return False
        from tidpc.resources import sha256
        manifest=json.loads((result/'manifest.json').read_text(encoding='utf-8'))
        from pathlib import Path
        for name,details in manifest['files'].items():
            if Path(name).name!=name or sha256(result/name)!=details['sha256']: raise ValueError('Artifact integrity failed')
        diagnostics=json.loads((result/'diagnostics.json').read_text(encoding='utf-8'))
        return finish(pk,token,'succeeded','Analysis complete',diagnostics=diagnostics,resource_version=manifest['resources'],result_dir=result.relative_to(settings.PRIVATE_ROOT).as_posix())
    except Exception:
        if process is not None and process.poll() is None: process.kill(); process.wait(timeout=5)
        finish(pk,token,'failed','Worker failed',error_code='worker_error',error_message='The worker could not complete this task. Retry or contact the administrator.')
        raise

def calculate(pk,attempt):
    from tidpc.core import analyze_compound,AnalysisConfig,AnalysisError
    from tidpc.resources import load_resources,sha256
    from tidpc.artifacts import export_result,write_json
    import pandas as pd
    job=Job.objects.get(pk=pk,attempt=attempt,status='running')
    directory=private_path(f'jobs/{pk}/{attempt}')
    try:
        def progress(stage):
            if not Job.objects.filter(pk=pk,attempt=attempt,status='running',cancel_requested=False).update(stage=stage):
                raise AnalysisError('cancelled','Analysis cancelled.')
        progress('Loading knowledge graph')
        if sha256(input_path(job))!=job.input_sha256: raise AnalysisError('input_changed','Stored input failed its integrity check.')
        resources=load_resources(settings.TIDPC_NODES,settings.TIDPC_EDGES,disease=job.disease_name)
        result=analyze_compound(pd.read_csv(input_path(job)),job.disease_name,resources,AnalysisConfig(**job.resolved_config),drug_id=str(job.id),progress=progress)
        result.config['upload_preprocessing']={'mapping':job.mapping,'parse_options':job.parse_options,
                                               'input_sha256':job.input_sha256,'original_sha256':job.upload.sha256,
                                               'disease_id':job.disease_id,'disease_name':job.disease_name}
        export_result(result,directory/'result')
    except Exception as exc:
        write_json(directory/'error.json',{'code':getattr(exc,'code','analysis_error'),'message':str(exc) if isinstance(exc,AnalysisError) else 'Analysis failed while processing the selected input or knowledge graph.'})
        raise

def recover_stale():
    for job in Job.objects.filter(status='running',heartbeat__lt=timezone.now()-timedelta(seconds=120)):
        finish(job.pk,job.attempt,'interrupted','Worker connection was lost. Retry this analysis.',error_code='worker_lost')

def cleanup_expired():
    now=timezone.now()
    deleted=0
    for job in Job.objects.filter(status__in=TERMINAL,expires__lte=now,files_deleted__isnull=True):
        directory=private_path(f'jobs/{job.pk}')
        if directory.exists(): shutil.rmtree(directory)
        Job.objects.filter(pk=job.pk).update(files_deleted=now,result_dir='')
        Event.objects.create(visitor=job.visitor,job=job,kind='task_files_expired',details={'retention_days':settings.TIDPC_RETENTION_DAYS})
        deleted+=1
    for upload in Upload.objects.filter(expires__lte=now,deleted__isnull=True):
        if upload.jobs.filter(status__in=['queued','running']).exists() or upload.jobs.filter(files_deleted__isnull=True).exists(): continue
        private_path(upload.storage_name).unlink(missing_ok=True)
        Upload.objects.filter(pk=upload.pk).update(deleted=now)
        Event.objects.create(visitor=upload.visitor,upload=upload,kind='upload_expired')
    return deleted
