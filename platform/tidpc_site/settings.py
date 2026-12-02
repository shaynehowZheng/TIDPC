import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE_DIR=ROOT/'platform'
DEBUG=os.environ.get('TIDPC_DEBUG','0')=='1'
SECRET_KEY=os.environ.get('TIDPC_SECRET_KEY','')
if not SECRET_KEY:
    if not DEBUG:
        from django.core.exceptions import ImproperlyConfigured
        raise ImproperlyConfigured('Set TIDPC_SECRET_KEY, or use TIDPC_DEBUG=1 for local development.')
    SECRET_KEY='local-development-only-not-for-deployment'
ALLOWED_HOSTS=os.environ.get('TIDPC_ALLOWED_HOSTS','127.0.0.1,localhost,testserver').split(',')
INSTALLED_APPS=['django.contrib.admin','django.contrib.auth','django.contrib.contenttypes','django.contrib.sessions','django.contrib.messages','django.contrib.staticfiles','discovery']
MIDDLEWARE=['django.middleware.security.SecurityMiddleware','django.contrib.sessions.middleware.SessionMiddleware',
            'django.middleware.common.CommonMiddleware','django.middleware.csrf.CsrfViewMiddleware',
            'django.contrib.auth.middleware.AuthenticationMiddleware','django.contrib.messages.middleware.MessageMiddleware',
            'django.middleware.clickjacking.XFrameOptionsMiddleware']
ROOT_URLCONF='tidpc_site.urls'
TEMPLATES=[{'BACKEND':'django.template.backends.django.DjangoTemplates','APP_DIRS':True,
            'OPTIONS':{'context_processors':['django.template.context_processors.request','django.contrib.auth.context_processors.auth','django.contrib.messages.context_processors.messages']}}]
WSGI_APPLICATION='tidpc_site.wsgi.application'
PRIVATE_ROOT=Path(os.environ.get('TIDPC_PRIVATE_ROOT',ROOT/'runtime')).resolve()
PRIVATE_ROOT.mkdir(parents=True,exist_ok=True)
if os.environ.get('POSTGRES_HOST'):
    DATABASES={'default':{'ENGINE':'django.db.backends.postgresql','NAME':os.environ.get('POSTGRES_DB','tidpc'),
                'USER':os.environ.get('POSTGRES_USER','tidpc'),'PASSWORD':os.environ['POSTGRES_PASSWORD'],
                'HOST':os.environ['POSTGRES_HOST'],'PORT':os.environ.get('POSTGRES_PORT','5432'),'CONN_MAX_AGE':60}}
else:
    DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':os.environ.get('TIDPC_DB',PRIVATE_ROOT/'db.sqlite3'),'OPTIONS':{'timeout':30}}}
DEFAULT_AUTO_FIELD='django.db.models.BigAutoField'
LANGUAGE_CODE='en-us'
TIME_ZONE='UTC'
USE_TZ=True
STATIC_URL='/static/'
STATIC_ROOT=Path(os.environ.get('TIDPC_STATIC_ROOT',PRIVATE_ROOT/'static'))
SESSION_COOKIE_HTTPONLY=True
SESSION_COOKIE_SAMESITE='Lax'
HTTPS_ENABLED=os.environ.get('TIDPC_HTTPS','0' if DEBUG else '1')=='1'
SESSION_COOKIE_SECURE=HTTPS_ENABLED
CSRF_COOKIE_SECURE=HTTPS_ENABLED
SECURE_PROXY_SSL_HEADER=('HTTP_X_FORWARDED_PROTO','https')
SECURE_SSL_REDIRECT=HTTPS_ENABLED and not DEBUG
SECURE_CONTENT_TYPE_NOSNIFF=True
SECURE_REFERRER_POLICY='same-origin'
X_FRAME_OPTIONS='DENY'
AUTH_PASSWORD_VALIDATORS=[
    {'NAME':'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME':'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME':'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME':'django.contrib.auth.password_validation.NumericPasswordValidator'}]
DATA_UPLOAD_MAX_MEMORY_SIZE=55*1024*1024
FILE_UPLOAD_MAX_MEMORY_SIZE=2*1024*1024
TIDPC_NODES=Path(os.environ.get('TIDPC_NODES',ROOT/'datasets/nodes.parquet'))
TIDPC_EDGES=Path(os.environ.get('TIDPC_EDGES',ROOT/'datasets/edges.parquet'))
TIDPC_CATALOG=Path(os.environ.get('TIDPC_CATALOG',PRIVATE_ROOT/'diseases.json'))
TIDPC_RETENTION_DAYS=30
TIDPC_JOB_TIMEOUT=int(os.environ.get('TIDPC_JOB_TIMEOUT','900'))
TIDPC_MAX_ACTIVE_JOBS=3
TIDPC_MAX_DAILY_JOBS=30
TIDPC_QUEUE=os.environ.get('TIDPC_QUEUE','database')
CELERY_BROKER_URL=os.environ.get('CELERY_BROKER_URL','redis://localhost:6379/0')
CELERY_TASK_IGNORE_RESULT=True
CELERY_TASK_ACKS_LATE=True
CELERY_WORKER_PREFETCH_MULTIPLIER=1
CELERY_TASK_SOFT_TIME_LIMIT=TIDPC_JOB_TIMEOUT+60
CELERY_TASK_TIME_LIMIT=TIDPC_JOB_TIMEOUT+90
CELERY_BEAT_SCHEDULE={'dispatch-durable-jobs':{'task':'discovery.tasks.dispatch','schedule':30.},
                     'expire-files':{'task':'discovery.tasks.cleanup','schedule':3600.},
                     'recover-workers':{'task':'discovery.tasks.recover','schedule':60.}}

SESSION_COOKIE_AGE=30*24*60*60
