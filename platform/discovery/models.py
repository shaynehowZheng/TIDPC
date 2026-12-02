import uuid
from datetime import timedelta
from django.db import models
from django.utils import timezone

def default_expiry():
    return timezone.now()+timedelta(days=30)

class Upload(models.Model):
    id=models.UUIDField(primary_key=True,default=uuid.uuid4,editable=False,verbose_name='Identifier')
    visitor=models.UUIDField(db_index=True,verbose_name='Visitor ID')
    original_name=models.CharField(max_length=255,verbose_name='Original filename')
    storage_name=models.CharField(max_length=255,verbose_name='Storage path')
    sha256=models.CharField(max_length=64,verbose_name='File hash')
    size=models.PositiveBigIntegerField(verbose_name='File size')
    created=models.DateTimeField(default=timezone.now,db_index=True,verbose_name='Created')
    expires=models.DateTimeField(default=default_expiry,db_index=True,verbose_name='Expires')
    deleted=models.DateTimeField(null=True,blank=True,verbose_name='Deleted')
    class Meta:
        verbose_name='Upload'
        verbose_name_plural='Uploads'
    def __str__(self): return self.original_name

class Job(models.Model):
    STATES=[('queued','Queued'),('running','Running'),('succeeded','Succeeded'),('failed','Failed'),('cancelled','Cancelled'),('timed_out','Timed out'),('interrupted','Interrupted')]
    id=models.UUIDField(primary_key=True,default=uuid.uuid4,editable=False,verbose_name='Identifier')
    visitor=models.UUIDField(db_index=True,verbose_name='Visitor ID')
    upload=models.ForeignKey(Upload,on_delete=models.PROTECT,related_name='jobs',verbose_name='Upload')
    request_id=models.UUIDField(verbose_name='Submission ID')
    disease_id=models.CharField(max_length=255,verbose_name='Disease ID')
    disease_name=models.CharField(max_length=500,verbose_name='Disease name')
    mapping=models.JSONField(verbose_name='Mapping and preprocessing')
    parse_options=models.JSONField(verbose_name='Parse options')
    parameters=models.JSONField(verbose_name='Parameters')
    resolved_config=models.JSONField(verbose_name='Resolved configuration')
    input_sha256=models.CharField(max_length=64,verbose_name='Normalized input hash')
    resource_version=models.JSONField(default=dict,verbose_name='Resource version')
    status=models.CharField(max_length=20,choices=STATES,default='queued',db_index=True,verbose_name='Task status')
    stage=models.CharField(max_length=255,default='Waiting for a worker',verbose_name='Stage')
    created=models.DateTimeField(default=timezone.now,db_index=True,verbose_name='Created')
    started=models.DateTimeField(null=True,blank=True,verbose_name='Started')
    finished=models.DateTimeField(null=True,blank=True,verbose_name='Finished')
    heartbeat=models.DateTimeField(null=True,blank=True,verbose_name='Last heartbeat')
    last_dispatch=models.DateTimeField(null=True,blank=True,verbose_name='Last dispatch')
    attempt=models.UUIDField(null=True,blank=True,verbose_name='Attempt ID')
    cancel_requested=models.BooleanField(default=False,verbose_name='Cancellation requested')
    error_code=models.CharField(max_length=100,blank=True,verbose_name='Error code')
    error_message=models.TextField(blank=True,verbose_name='Error message')
    diagnostics=models.JSONField(default=dict,verbose_name='Diagnostics')
    result_dir=models.CharField(max_length=255,blank=True,verbose_name='Result directory')
    expires=models.DateTimeField(null=True,blank=True,db_index=True,verbose_name='Expires')
    files_deleted=models.DateTimeField(null=True,blank=True,verbose_name='Files deleted')
    class Meta:
        verbose_name='Analysis task'
        verbose_name_plural='Analysis tasks'
        constraints=[models.UniqueConstraint(fields=['visitor','request_id'],name='unique_submission_per_visitor')]
    def __str__(self): return f'{self.id} / {self.status}'

class Event(models.Model):
    created=models.DateTimeField(default=timezone.now,db_index=True,verbose_name='Created')
    visitor=models.UUIDField(null=True,blank=True,db_index=True,verbose_name='Visitor ID')
    kind=models.CharField(max_length=64,db_index=True,verbose_name='Event type')
    upload=models.ForeignKey(Upload,null=True,blank=True,on_delete=models.PROTECT,verbose_name='Upload')
    job=models.ForeignKey(Job,null=True,blank=True,on_delete=models.PROTECT,verbose_name='Analysis task')
    details=models.JSONField(default=dict,verbose_name='Details')
    class Meta:
        verbose_name='Audit event'
        verbose_name_plural='Audit events'
        ordering=['-created']
