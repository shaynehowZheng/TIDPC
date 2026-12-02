import json
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from django.test import TestCase, SimpleTestCase, Client
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse
from tidpc.inputs import ColumnMapping, normalize_upload, duplicate_rows, parse_table, resolve_mapping, suggest_columns, detect_fc_scale
from tidpc.core import AnalysisError
from discovery import catalog
from discovery.models import Job, Event

class InputReviewTests(SimpleTestCase):

    def test_column_names_and_fc_conversion(self):
        columns=['Gene Symbol','log2_FC','log10_p','log10_adjp','unrelated_pvalue_notes']
        self.assertEqual(suggest_columns(columns),dict(gene=columns[0],log2fc=columns[1],pvalue=columns[2],fdr=columns[3]))
        self.assertEqual(suggest_columns(['pvalue_notes','genealogical']),{})
        frame=pd.DataFrame({'g':['A','A','B'],'fc':[1.,9.,4.],'p':[.1,.2,.3],'fdr':[.2,.3,.4]})
        mapping=ColumnMapping('g','fc','p','fdr',fc_scale='auto')
        self.assertEqual(detect_fc_scale(frame.fc),'ratio')
        out=normalize_upload(frame,mapping,'mean')
        self.assertAlmostEqual(out.log2_FC.iloc[0],np.log2(5.))
        manual=normalize_upload(frame,ColumnMapping('g','fc','p','fdr',fc_scale='log2'),'max')
        self.assertEqual(manual.log2_FC.iloc[0],9.)
        frame.loc[0,'fc']=0
        with self.assertRaises(AnalysisError):normalize_upload(frame,mapping,'mean')
        frame.loc[0,'fc']=-1
        self.assertEqual(resolve_mapping(frame,mapping).fc_scale,'log2')

    def test_auto_full_column_and_original_scale_aggregation(self):
        frame=pd.DataFrame({'g':[' a ','A','B'],'fc':[-5.,2.,1.],'p':[.1,.3,.5],'fdr':[.2,.4,.6]})
        mapping=ColumnMapping('g','fc','p','fdr')
        self.assertEqual(resolve_mapping(frame,mapping).p_scale,'probability')
        for method,fc,p in [('max',2.,.3),('median',-1.5,.2),('mean',-1.5,.2)]:
            out=normalize_upload(frame,mapping,method).set_index('Gene Symbol')
            self.assertAlmostEqual(out.loc['A','log2_FC'],fc)
            self.assertAlmostEqual(out.loc['A','log10_p'],-np.log10(p))
        with self.assertRaises(AnalysisError): normalize_upload(frame,mapping)
        frame.loc[2,'p']=2
        self.assertEqual(resolve_mapping(frame,mapping).p_scale,'neglog10')
        frame.loc[0,'p']=float('nan')
        with self.assertRaises(AnalysisError): normalize_upload(frame,mapping,'mean')

    def test_supplied_example_requires_explicit_missing_gene_exclusion(self):
        frame,_=parse_table(Path(__file__).resolve().parents[1]/'platform/example/example.csv')
        mapping=ColumnMapping(**suggest_columns(frame.columns))
        genes=frame[mapping.gene].astype('string').str.strip().str.upper()
        missing=genes.isna() | genes.eq('')
        if missing.any():
            with self.assertRaises(AnalysisError):
                normalize_upload(frame,mapping,'mean')
        result=normalize_upload(frame,mapping,'mean',True)
        self.assertEqual(len(result),genes.loc[~missing].nunique())
        self.assertFalse(result['Gene Symbol'].duplicated().any())

    def test_three_row_median_differs_from_mean(self):
        frame=pd.DataFrame({'g':['A']*3,'fc':[-5,2,15],'p':[.1,.2,.9],'fdr':[.1,.2,.9]})
        mapping=ColumnMapping('g','fc','p','fdr')
        for method,fc,pvalue in [('max',15,.9),('median',2,.2),('mean',4,.4)]:
            result=normalize_upload(frame,mapping,method)
            self.assertAlmostEqual(result.log2_FC.iloc[0],fc)
            self.assertAlmostEqual(result.log10_p.iloc[0],-np.log10(pvalue))

    def test_duplicate_file_rows_and_all_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'input.csv'
            p.write_text('gene,fc,p,fdr,extra\nA,1,.1,.2,first\n\n a ,3,.3,.4,second\nB,1,.2,.3,third\n')
            frame,_=parse_table(p)
            rows,numbers=duplicate_rows(frame,'gene')
            self.assertEqual(numbers,[2,4])
            self.assertEqual(list(rows.extra),['first','second'])

    def test_exact_match_before_limit(self):
        entries=[{'id':str(i),'name':f'cancer subtype {i}','aliases':[]} for i in range(80)]
        entries.extend([{'id':'exact','name':'cancer','aliases':[]},{'id':'alias','name':'neoplasm','aliases':['cancer']}])
        with patch.object(catalog,'catalog',return_value={'diseases':entries}):
            self.assertEqual([d['id'] for d in catalog.search(' Cancer ')[:2]],['exact','alias'])
            self.assertEqual(len(catalog.search('cancer')),50)
            self.assertEqual(catalog.search('unmatched'),[])

    def test_normalized_disease_search_and_index_refresh(self):
        entries=[
            {'id':'MONDO_123','name':'non-alcoholic steatohepatitis','aliases':['NASH']},
            {'id':'other','name':'Café disease','aliases':['Alpha & beta disease']},
            {'id':'exact','name':'Non alcoholic steatohepatitis','aliases':[]}]
        with patch.object(catalog,'catalog',return_value={'diseases':entries}):
            for query in ['Non alcoholic steatohepatitis','nonalcoholic steatohepatitis',
                          'NON  ALCOHOLIC  STEATOHEPATITIS','non\u2011alcoholic steatohepatitis']:
                self.assertIn('MONDO_123',[d['id'] for d in catalog.search(query)])
            self.assertEqual(catalog.search('Non alcoholic steatohepatitis')[0]['id'],'exact')
            for query in ['MONDO:123','NASH']:
                self.assertEqual(catalog.search(query)[0]['id'],'MONDO_123')
            for query in ['cafe disease','alpha and beta disease']:
                self.assertEqual(catalog.search(query)[0]['id'],'other')
            self.assertEqual(catalog.search('---'),[])
        with patch.object(catalog,'catalog',return_value={'diseases':[]}):
            self.assertEqual(catalog.search('NASH'),[])

class PlatformTests(TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        root=Path(self.temp.name)
        disease_file=root/'diseases.json'
        disease_file.write_text(json.dumps({'diseases':[{'id':'d','name':'hepatocellular carcinoma','aliases':[]}]}))
        self.override=self.settings(PRIVATE_ROOT=root,TIDPC_CATALOG=disease_file)
        self.override.enable()
        self.addCleanup(self.override.disable)
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(catalog._read.cache_clear)

    def upload(self,duplicate=True):
        body=b'gene,fc,p,fdr,note\nA,1,.01,.02,one\nA,3,.03,.04,two\n' if duplicate else b'gene,fc,p,fdr,note\nA,1,.01,.02,one\nB,3,.03,.04,two\n'
        response=self.client.post(reverse('home'),{'file':SimpleUploadedFile('input.csv',body)})
        self.assertEqual(response.status_code,302)
        return response.url

    def params(self):
        return {'action':'run','gene':'gene','log2fc':'fc','pvalue':'p','fdr':'fdr',
                'p_scale':'auto','fdr_scale':'auto','disease_id':'d','abs_log2fc_cutoff':0,'fdr_cutoff':.05,
                'request_id':str(uuid.uuid4()),'duplicate_policy':'mean'}



    def test_english_platform_and_legacy_system_messages(self):
        import importlib
        from django.apps import apps
        from django.db import connection
        response=self.client.get(reverse('home'))
        self.assertContains(response,'Find the proteins that matter.')
        self.assertContains(response,'lang="en"')
        self.assertEqual(Job._meta.get_field('stage').default,'Waiting for a worker')
        self.assertEqual(dict(Job.STATES)['queued'],'Queued')
        url=self.upload(duplicate=False)
        self.client.post(url,self.params())
        job=Job.objects.get()
        legacy='\u6b63\u5728\u7b49\u5f85\u5206\u6790\u8fdb\u7a0b'
        Job.objects.filter(pk=job.pk).update(stage=legacy)
        migration=importlib.import_module('discovery.migrations.0004_english_platform')
        from types import SimpleNamespace
        migration.translate_system_messages(apps,SimpleNamespace(connection=connection))
        job.refresh_from_db()
        self.assertEqual(job.stage,'Waiting for a worker')

    def test_initial_mapping_and_conditional_default_max(self):
        url=self.upload()
        response=self.client.get(url,{'disease':'d'})
        form=response.context['form']
        self.assertEqual(form['gene'].value(),'gene')
        self.assertEqual(form['fc_scale'].value(),'ratio')
        self.assertEqual(form['p_scale'].value(),'probability')
        self.assertTrue(form['skip_missing_genes'].value())
        self.assertNotContains(response,'id_duplicate_policy')
        params=self.params()
        params.pop('duplicate_policy')
        response=self.client.post(url,params)
        self.assertEqual(response.context['form']['duplicate_policy'].value(),'max')
        self.assertEqual(Job.objects.count(),0)
        params['review_token']=response.context['review_token']
        self.assertEqual(self.client.post(url,params).status_code,302)
        self.assertEqual(Job.objects.get().mapping['duplicate_policy'],'max')
        self.assertEqual(Job.objects.get().mapping['resolved_fc_scale'],'ratio')

    def test_review_required_even_when_policy_posted_and_audit(self):
        url=self.upload()
        params=self.params()
        response=self.client.post(url,params)
        self.assertEqual(Job.objects.count(),0)
        self.assertContains(response,'Duplicate gene symbols')
        self.assertContains(response,'one')
        self.assertContains(response,'two')
        params['review_token']=response.context['review_token']
        response=self.client.post(url,params)
        self.assertEqual(response.status_code,302)
        job=Job.objects.get()
        self.assertEqual(job.mapping['resolved_p_scale'],'probability')
        self.assertEqual(job.resolved_config['thermal_basis'],'adjusted')
        self.assertEqual(job.parameters['thermal_basis'],'adjusted')
        self.assertEqual(job.mapping['duplicate_policy'],'mean')
        self.assertEqual(Event.objects.filter(kind='analysis_submitted').count(),1)
        self.client.post(url,params)
        self.assertEqual(Job.objects.count(),1)
        outsider=Client()
        self.assertEqual(outsider.get(response.url).status_code,404)

    def test_changed_mapping_requires_review_and_pagination_never_submits(self):
        url=self.upload()
        params=self.params()
        response=self.client.post(url,params)
        params['review_token']=response.context['review_token']
        params['p_scale']='neglog10'
        response=self.client.post(url,params)
        self.assertEqual(Job.objects.count(),0)
        params['review_token']=response.context['review_token']
        params['duplicate_page']='1'
        response=self.client.post(url,params)
        self.assertEqual(Job.objects.count(),0)

    def test_all_duplicate_rows_are_available_across_pages(self):
        rows=['gene,fc,p,fdr,note']+[f'A,{i},.01,.02,note{i}' for i in range(52)]
        upload=self.client.post(reverse('home'),{'file':SimpleUploadedFile('input.csv',('\n'.join(rows)+'\n').encode())})
        params=self.params()
        response=self.client.post(upload.url,params)
        self.assertEqual(response.context['duplicate_page'].paginator.count,52)
        self.assertEqual(len(response.context['duplicate_page']),50)
        params['review_token']=response.context['review_token']
        params['duplicate_page']='2'
        response=self.client.post(upload.url,params)
        self.assertEqual(len(response.context['duplicate_page']),2)
        self.assertContains(response,'note51')
        self.assertEqual(Job.objects.count(),0)

    def test_unique_upload_and_example(self):
        response=self.client.post(self.upload(False),self.params())
        self.assertEqual(response.status_code,302)
        response=self.client.get(reverse('example_download'))
        self.assertEqual(response.status_code,200)
        self.assertIn(b'Gene,log2FC,p',b''.join(response.streaming_content))
        self.assertEqual(self.client.get(reverse('health')).status_code,200)

    def test_production_http_sessions(self):
        with self.settings(DEBUG=False,SESSION_COOKIE_SECURE=False,CSRF_COOKIE_SECURE=False,SECURE_SSL_REDIRECT=False):
            response=self.client.get(reverse('home'))
            self.assertEqual(response.status_code,200)
            self.assertFalse(response.cookies['sessionid']['secure'])

    def test_private_network_payload_and_retention(self):
        from datetime import timedelta
        from django.utils import timezone
        self.client.post(self.upload(False),self.params())
        job=Job.objects.get()
        directory=Path(self.temp.name)/'network'
        directory.mkdir()
        (directory/'nodes.csv').write_text('node,role\nA,candidate_protein_stabilized\nd,disease\n',encoding='utf-8')
        (directory/'candidates.csv').write_text('Gene,TIDPC_Rank,TIDPC_Score,Signed_log2FC,P_Val\nA,1,inf,2,3\n',encoding='utf-8')
        (directory/'edges.csv').write_text('source,target,relation,score\nA,d,disease_protein,0.5\nA,A,protein_protein,0.2\nA,missing,protein_protein,0.1\n',encoding='utf-8')
        job.result_dir='network'
        job.status='succeeded'
        job.expires=timezone.now()+timedelta(days=30)
        job.save()
        url=reverse('job_network',args=[job.pk])
        response=self.client.get(url)
        self.assertEqual(response.status_code,200)
        self.assertEqual(response['Cache-Control'],'private, no-store')
        payload=response.json()
        self.assertEqual(len(payload['edges']),1)
        self.assertNotContains(self.client.get(reverse('download',args=[job.pk,'edges.csv'])),'A,A,protein_protein')
        (directory/'manifest.json').write_text(json.dumps({'files':{}}),encoding='utf-8')
        manifest=self.client.get(reverse('download',args=[job.pk,'manifest.json'])).json()
        import hashlib
        downloaded=self.client.get(reverse('download',args=[job.pk,'edges.csv'])).content
        self.assertEqual(manifest['files']['edges.csv']['sha256'],hashlib.sha256(downloaded).hexdigest())
        self.assertEqual(payload['nodes'][0]['rank'],1)
        self.assertIsNone(payload['nodes'][0]['score'])
        self.assertEqual(payload['nodes'][1]['label'],'hepatocellular carcinoma')
        self.assertEqual(Event.objects.filter(kind='network_viewed',job=job).count(),1)
        self.assertEqual(Client().get(url).status_code,404)
        self.assertEqual(self.client.post(url).status_code,405)
        for fields in ({'status':'running'},{'status':'succeeded','files_deleted':timezone.now()},
                       {'files_deleted':None,'expires':timezone.now()-timedelta(seconds=1)}):
            Job.objects.filter(pk=job.pk).update(**fields)
            self.assertEqual(self.client.get(url).status_code,404)
        Job.objects.filter(pk=job.pk).update(expires=timezone.now()+timedelta(days=30))
        (directory/'edges.csv').write_text('',encoding='utf-8')
        self.assertEqual(self.client.get(url).json()['edges'],[])
        (directory/'edges.csv').unlink()
        response=self.client.get(url)
        self.assertEqual(response.status_code,404)
        self.assertIn('error',response.json())
