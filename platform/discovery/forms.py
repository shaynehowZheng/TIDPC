from django import forms
from tidpc.inputs import MAX_BYTES

class UploadForm(forms.Form):
    file=forms.FileField(label='Protein measurement table',help_text='One compound. .xlsx, .csv or delimited .txt; up to 50 MB.')
    def clean_file(self):
        value=self.cleaned_data['file']
        if value.size>MAX_BYTES: raise forms.ValidationError('Maximum upload size is 50 MB.')
        if not value.name.lower().endswith(('.csv','.xlsx','.txt')): raise forms.ValidationError('Choose .xlsx, .csv or .txt.')
        return value

class ParseForm(forms.Form):
    sheet=forms.CharField(required=False,label='Worksheet',help_text='Leave blank for the first worksheet.')
    header=forms.IntegerField(min_value=1,max_value=101,initial=1,label='Header row')
    delimiter=forms.ChoiceField(label='Delimiter',choices=[('auto','Automatic'),(',','Comma'),('\t','Tab'),(';','Semicolon')])
    encoding=forms.ChoiceField(label='Text encoding',choices=[('utf-8-sig','UTF-8'),('gb18030','GB18030'),('utf-16','UTF-16')])

class AnalysisForm(forms.Form):
    gene=forms.ChoiceField(label='Gene symbol column')
    log2fc=forms.ChoiceField(label='FC column')
    fc_scale=forms.ChoiceField(required=False,label='FC representation',choices=[('auto','Automatic'),('log2','log2FC'),('ratio','Raw ratio FC')])
    pvalue=forms.ChoiceField(label='P value column')
    p_scale=forms.ChoiceField(label='P value representation',choices=[('auto','Automatic'),('probability','Probability (0 to 1)'),('neglog10','−log10(P)')])
    fdr=forms.ChoiceField(label='FDR column')
    fdr_scale=forms.ChoiceField(label='FDR representation',choices=[('auto','Automatic'),('probability','Probability (0 to 1)'),('neglog10','−log10(FDR)')])
    skip_missing_genes=forms.BooleanField(required=False,initial=True,label='Exclude rows without a gene symbol',help_text='Only empty gene identifiers are excluded; all other rows remain subject to validation.')
    duplicate_policy=forms.ChoiceField(required=False,label='Resolve all duplicate gene symbols',initial='max',choices=[('max','Max'),('median','Median'),('mean','Mean')],help_text='Aggregate the uploaded FC, P and FDR values separately, then convert their representations. Max means the numerical maximum, not the largest absolute value.')
    disease_id=forms.CharField(widget=forms.HiddenInput)
    abs_log2fc_cutoff=forms.FloatField(initial=0,min_value=0,max_value=100,label='Minimum absolute log2FC',help_text='Strictly greater than this value.')
    fdr_cutoff=forms.FloatField(initial=.05,min_value=.000000000001,max_value=1,label='Maximum FDR',help_text='Strictly less than this value. Uploaded FDR is used as supplied.')
    request_id=forms.UUIDField(widget=forms.HiddenInput)
    def __init__(self,*args,columns=(),**kwargs):
        super().__init__(*args,**kwargs)
        for name in ['gene','log2fc','pvalue','fdr']:
            self.fields[name].choices=[('','Choose a column')]+[(c,'p' if c=='P_Val' else c) for c in columns]

    def clean_fc_scale(self):
        return self.cleaned_data.get('fc_scale') or 'auto'
