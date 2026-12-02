from pathlib import Path
from django.conf import settings

def private_path(relative):
    root=settings.PRIVATE_ROOT.resolve()
    target=(root/relative).resolve()
    if target==root or not target.is_relative_to(root):
        raise ValueError('Storage path is outside private storage.')
    return target

def input_path(job):
    return private_path(f'jobs/{job.id}/input.csv')
