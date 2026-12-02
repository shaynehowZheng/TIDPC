from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
import hashlib
import json
import uuid
import pandas as pd
from django.conf import settings
from django.core.paginator import Paginator
from django.core import signing
from django.db import transaction,IntegrityError
from django.http import FileResponse,Http404,JsonResponse,HttpResponse
from django.shortcuts import render,redirect,get_object_or_404
from django.utils import timezone
from django.views.decorators.http import require_POST,require_http_methods
from tidpc.core import AnalysisConfig,AnalysisError
from tidpc.inputs import ParseOptions,ColumnMapping,parse_table,normalize_upload,duplicate_rows,resolve_mapping,detect_scale,detect_fc_scale,suggest_columns
from tidpc.resources import sha256
from .models import Upload,Job,Event
from .forms import UploadForm,ParseForm,AnalysisForm
from .storage import private_path,input_path
from . import catalog

def visitor(request):
    if 'visitor' not in request.session: request.session['visitor']=str(uuid.uuid4())
    return request.session['visitor']

def event(request,kind,**kwargs):
    return Event.objects.create(visitor=visitor(request),kind=kind,**kwargs)

def owned(request,model,pk):
    return get_object_or_404(model,pk=pk,visitor=visitor(request))

@require_http_methods(['GET','POST'])
def home(request):
    form=UploadForm(request.POST or None,request.FILES or None)
    if request.method=='POST':
        if Upload.objects.filter(visitor=visitor(request),created__gte=timezone.now()-timedelta(days=1)).count()>=50:
            form.add_error(None,'Daily upload limit reached. Please return tomorrow.')
        elif form.is_valid():
            uploaded=form.cleaned_data['file']
            item=Upload(visitor=visitor(request),original_name=Path(uploaded.name).name[:255],size=uploaded.size)
            item.storage_name=f'uploads/{item.id}{Path(uploaded.name).suffix.lower()}'
            path=private_path(item.storage_name)
            path.parent.mkdir(parents=True,exist_ok=True)
            try:
                with path.open('xb') as stream:
                    for chunk in uploaded.chunks(): stream.write(chunk)
                item.sha256=sha256(path)
                item.save()
            except Exception:
                path.unlink(missing_ok=True)
                raise
            event(request,'upload_received',upload=item,details={'bytes':item.size,'sha256':item.sha256})
            return redirect('configure',pk=item.pk)
        event(request,'upload_rejected',details={'reason':'file_validation_or_quota'})
    else:
        event(request,'visit',details={'page':'upload'})
    return render(request,'discovery/home.html',{'form':form})

def parsed(upload,options):
    return parse_table(private_path(upload.storage_name),options)

@require_http_methods(['GET','POST'])
def configure(request,pk):
    upload=owned(request,Upload,pk)
    if upload.deleted or upload.expires<timezone.now():
        return render(request,'discovery/error.html',{'title':'Upload expired','message':'Upload the measurement table again to start an analysis.'},status=410)
    saved=request.session.get('parse_'+str(pk),{'sheet':'','header':1,'delimiter':'auto','encoding':'utf-8-sig'})
    parse_form=ParseForm(request.POST if request.POST.get('action')=='parse' else saved)
    general_error=''
    if parse_form.is_valid():
        data=parse_form.cleaned_data
        saved=data
        request.session['parse_'+str(pk)]=data
    else:
        data=saved
    options=ParseOptions(sheet=data['sheet'] or 0,header=data['header']-1,delimiter=data['delimiter'],encoding=data['encoding'])
    raw,info=None,{}
    try:
        raw,info=parsed(upload,options)
    except Exception as exc:
        general_error=str(exc) if isinstance(exc,(AnalysisError,UnicodeError)) else 'Could not parse this table. Check the worksheet and header row, or export a CSV.'
        if request.method=='POST': event(request,'parse_failed',upload=upload,details={'code':getattr(exc,'code','parse_error')})
    selected=None
    if request.GET.get('disease'):
        try: selected=catalog.resolve(request.GET['disease'])
        except (ValueError,OSError): general_error='The selected disease is unavailable.'
    if request.POST.get('disease_id'):
        try: selected=catalog.resolve(request.POST['disease_id'])
        except (ValueError,OSError): pass
    initial=suggest_columns(raw.columns) if raw is not None else {}
    initial.update({'request_id':uuid.uuid4(),'disease_id':selected['id'] if selected else '', 'skip_missing_genes':True})
    for field, column_field, detector in [('p_scale','pvalue',detect_scale),('fdr_scale','fdr',detect_scale),('fc_scale','log2fc',detect_fc_scale)]:
        try: initial[field]=detector(raw[initial[column_field]])
        except (KeyError, TypeError, AnalysisError): initial[field]='auto'
    posted=request.POST.copy() if request.POST.get('action')=='run' else None
    if posted is not None and not posted.get('duplicate_policy'): posted['duplicate_policy']='max'
    form=AnalysisForm(posted,
                      columns=list(raw.columns) if raw is not None else [],
                      initial=initial)
    duplicate_page=None
    review_token=''
    detected={}
    column_scales={}
    fc_scales={}
    missing_gene_count=0
    if raw is not None:
        for column in raw.columns:
            try: column_scales[column]=detect_scale(raw[column])
            except AnalysisError: pass
            try: fc_scales[column]=detect_fc_scale(raw[column])
            except AnalysisError: pass
        gene_column=request.POST.get('gene','')
        if gene_column in raw:
            gene_values=raw[gene_column].astype('string').str.strip()
            missing_gene_count=int((gene_values.isna() | gene_values.eq('')).sum())
        duplicate_frame,numbers=duplicate_rows(raw,request.POST.get('gene',''))
        if len(duplicate_frame):
            rows=[{'number':n,'values':values} for n,values in zip(numbers,duplicate_frame.fillna('').astype(str).values.tolist())]
            duplicate_page=Paginator(rows,50).get_page(request.POST.get('duplicate_page',1))
    if request.method=='POST' and request.POST.get('action')=='run' and raw is not None and form.is_valid():
        try:
            disease=catalog.resolve(form.cleaned_data['disease_id'])
            mapping=ColumnMapping(**{k:form.cleaned_data[k] for k in ['gene','log2fc','pvalue','p_scale','fdr','fdr_scale','fc_scale']})
            resolved=resolve_mapping(raw,mapping)
            detected={'P':resolved.p_scale,'FDR':resolved.fdr_scale}
            if duplicate_page:
                expected={'upload':str(upload.pk),'sha256':upload.sha256,'mapping':asdict(mapping),'parse':asdict(options)}
                review_token=signing.dumps(expected,salt='duplicate-review')
                try:
                    reviewed=signing.loads(request.POST.get('review_token',''),salt='duplicate-review',max_age=3600)==expected
                except signing.BadSignature:
                    reviewed=False
                if not reviewed or request.POST.get('duplicate_page'):
                    raise AnalysisError('duplicate_review', 'Duplicate gene symbols found. Review all affected rows below and choose one aggregation method, then run again.')
            measurements=normalize_upload(raw,resolved,form.cleaned_data['duplicate_policy'] or None,form.cleaned_data['skip_missing_genes'])
            config=AnalysisConfig(abs_log2fc_cutoff=form.cleaned_data['abs_log2fc_cutoff'],fdr_cutoff=form.cleaned_data['fdr_cutoff'],thermal_basis='adjusted')
            existing=Job.objects.filter(visitor=visitor(request),request_id=form.cleaned_data['request_id']).first()
            if existing: return redirect('job',pk=existing.pk)
            if Job.objects.filter(visitor=visitor(request),status__in=['queued','running']).count()>=settings.TIDPC_MAX_ACTIVE_JOBS:
                raise ValueError('Three analyses are already active. Wait for a result or cancel a queued task.')
            if Job.objects.filter(visitor=visitor(request),created__gte=timezone.now()-timedelta(days=1)).count()>=settings.TIDPC_MAX_DAILY_JOBS:
                raise ValueError('Daily analysis limit reached. Please return tomorrow.')
            job=Job(visitor=visitor(request),upload=upload,request_id=form.cleaned_data['request_id'],
                    disease_id=disease['id'],disease_name=disease['name'],mapping={**asdict(mapping),'resolved_fc_scale':resolved.fc_scale,'resolved_p_scale':resolved.p_scale,'resolved_fdr_scale':resolved.fdr_scale,'duplicate_policy':form.cleaned_data['duplicate_policy'] or None,'skip_missing_genes':form.cleaned_data['skip_missing_genes'],'excluded_missing_genes':int((raw[mapping.gene].astype('string').str.strip().isna() | raw[mapping.gene].astype('string').str.strip().eq('')).sum()) if form.cleaned_data['skip_missing_genes'] else 0},parse_options=asdict(options),
                    parameters={'abs_log2fc_cutoff':config.abs_log2fc_cutoff,'fdr_cutoff':config.fdr_cutoff,'thermal_basis':config.thermal_basis},
                    resolved_config=asdict(config))
            path=input_path(job)
            path.parent.mkdir(parents=True,exist_ok=False)
            measurements.to_csv(path,index=False)
            job.input_sha256=sha256(path)
            try:
                with transaction.atomic():
                    job.save()
                    Event.objects.create(visitor=job.visitor,kind='analysis_submitted',upload=upload,job=job,
                                         details={'mapping':job.mapping,'parameters':job.parameters})
            except IntegrityError:
                path.unlink(missing_ok=True)
                path.parent.rmdir()
                existing=Job.objects.filter(visitor=visitor(request),request_id=form.cleaned_data['request_id']).first()
                if existing: return redirect('job',pk=existing.pk)
                raise
            return redirect('job',pk=job.pk)
        except (ValueError,OSError) as exc:
            form.add_error(None,str(exc))
            event(request,'analysis_validation_failed',upload=upload,details={'code':getattr(exc,'code','validation')})
    matches=[]
    query=request.GET.get('q','')[:100]
    try: matches=catalog.search(query)
    except (OSError,ValueError,KeyError):
        general_error='The disease catalog is not available yet. An administrator needs to prepare the knowledge graph.'
    preview=raw.head(8).fillna('').astype(str).values.tolist() if raw is not None else []
    return render(request,'discovery/configure.html',{'upload':upload,'parse_form':parse_form,'form':form,
        'info':info,'preview':preview,'general_error':general_error,'selected':selected,'matches':matches,'query':query,'duplicate_page':duplicate_page,'review_token':review_token,'detected':detected,'column_scales':column_scales,'fc_scales':fc_scales,'missing_gene_count':missing_gene_count})

def jobs(request):
    records=Job.objects.filter(visitor=visitor(request)).order_by('-created')
    return render(request,'discovery/jobs.html',{'page':Paginator(records,20).get_page(request.GET.get('page'))})

def job_detail(request,pk):
    job=owned(request,Job,pk)
    event(request,'job_viewed',job=job)
    context={'job':job,'thermal_basis':job.resolved_config.get('thermal_basis','raw'),'page':None,'query':request.GET.get('q','')[:100]}
    if job.status=='succeeded' and not job.files_deleted and (not job.expires or job.expires>timezone.now()):
        path=private_path(job.result_dir)/'candidates.csv'
        if path.exists():
            frame=pd.read_csv(path).sort_values(['TIDPC_Rank','Gene'],kind='stable')
            if context['query']: frame=frame[frame.Gene.str.contains(context['query'],case=False,regex=False)]
            frame['p']=frame['P_Val']
            if 'log10_adjp' not in frame: frame['log10_adjp']=float('nan')
            columns=['TIDPC_Rank','Gene','TIDPC_Score','p','log10_adjp','DiseaseWeighted_PageRank','TIDPC_Rank_Change_From_P']
            context['page']=Paginator(frame[columns].to_dict('records'),25).get_page(request.GET.get('page'))
    return render(request,'discovery/job.html',context)

def job_status(request,pk):
    job=owned(request,Job,pk)
    response=JsonResponse({'status':job.status,'stage':job.stage,'cancel_requested':job.cancel_requested})
    response['Cache-Control']='no-store'
    return response

@require_POST
def cancel(request,pk):
    job=owned(request,Job,pk)
    from .worker import finish
    if job.status=='queued':
        if Job.objects.filter(pk=pk,status='queued').update(cancel_requested=True):
            finish(pk,None,'cancelled','Cancelled before execution')
    elif job.status=='running':
        Job.objects.filter(pk=pk,status='running').update(cancel_requested=True)
    event(request,'cancel_requested',job=job)
    return redirect('job',pk=pk)

@require_POST
def retry(request,pk):
    job=owned(request,Job,pk)
    if job.status in {'failed','timed_out','interrupted','cancelled'} and not job.upload.deleted:
        return redirect('configure',pk=job.upload_id)
    return redirect('job',pk=pk)

def download(request,pk,name):
    job=owned(request,Job,pk)
    if job.status!='succeeded' or job.files_deleted or (job.expires and job.expires<=timezone.now()): raise Http404
    if name not in {'candidates.csv','diagnostics.json','config.json','manifest.json','nodes.csv','edges.csv'}: raise Http404
    path=private_path(job.result_dir)/name
    if not path.is_file(): raise Http404
    event(request,'result_downloaded',job=job,details={'artifact':name})
    if name in {'edges.csv','manifest.json'}:
        from tidpc.artifacts import public_edge_csv
        edge_path=path.parent/'edges.csv'
        if name=='edges.csv':
            body=public_edge_csv(edge_path)
            content_type='text/csv; charset=utf-8'
        else:
            manifest=json.loads(path.read_text(encoding='utf-8'))
            if edge_path.is_file():
                body=public_edge_csv(edge_path)
                manifest.setdefault('files',{})['edges.csv']={'sha256':hashlib.sha256(body).hexdigest(),'bytes':len(body)}
            body=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
            content_type='application/json'
        response=HttpResponse(body,content_type=content_type)
        response['Content-Disposition']=f'attachment; filename="{name}"'
    else:
        response=FileResponse(path.open('rb'),as_attachment=True,filename=name)
    response['Cache-Control']='private, no-store'
    return response

def not_found(request,exception=None):
    return render(request,'discovery/error.html',{'title':'Page not available','message':'This page may have expired or belongs to a different browser session.'},status=404)
def server_error(request):
    return render(request,'discovery/error.html',{'title':'Could not complete this request','message':'Please reload the page. Submitted analyses remain in My analyses.'},status=500)

def example_download(request):
    path=settings.BASE_DIR/'example'/'example.csv'
    if not path.is_file(): raise Http404
    event(request,'example_downloaded',details={'disease':'myeloid leukemia'})
    return FileResponse(path.open('rb'),as_attachment=True,filename='example.csv')

def health(request):
    from django.db import connection
    try:
        with connection.cursor() as cursor: cursor.execute('SELECT 1')
        if not settings.TIDPC_CATALOG.is_file(): raise OSError('catalog')
    except Exception:
        return JsonResponse({'status':'unavailable'},status=503)
    return JsonResponse({'status':'ok'})


@require_http_methods(['GET'])
def job_network(request, pk):
    job = owned(request, Job, pk)
    if job.status != 'succeeded' or job.files_deleted or (job.expires and job.expires <= timezone.now()):
        raise Http404
    from .network import network_payload
    try:
        payload = network_payload(private_path(job.result_dir), job.disease_name)
    except (OSError, ValueError, KeyError):
        response = JsonResponse({'error': 'Network files are unavailable. Download the available results or retry the analysis.'}, status=404)
    else:
        event(request, 'network_viewed', job=job)
        response = JsonResponse(payload)
    response['Cache-Control'] = 'private, no-store'
    return response
