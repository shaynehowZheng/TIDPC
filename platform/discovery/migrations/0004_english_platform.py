"""Use English admin labels and translate known historical system messages."""
from django.db import migrations

# Escaped legacy literals are lookup values, never new UI text or uploaded data.
MESSAGES = {
    "\u901a\u8fc7\u6570\u636e\u5e93\u9886\u53d6\u4efb\u52a1\uff0c\u5e76\u5728\u53d7\u9650\u5b50\u8fdb\u7a0b\u5185\u6267\u884c\u5206\u6790\u3002": "DB-backed job claiming and bounded subprocess execution.",
    "\u5206\u6790\u5df2\u5b8c\u6210": "Analysis complete",
    "\u6b63\u5728\u52a0\u8f7d\u77e5\u8bc6\u56fe\u8c31": "Loading knowledge graph",
    "\u5206\u6790\u8fdb\u7a0b\u8fde\u63a5\u4e2d\u65ad\uff0c\u8bf7\u91cd\u8bd5\u3002": "Worker connection was lost. Retry this analysis.",
    "\u6b63\u5728\u542f\u52a8\u5206\u6790": "Starting analysis",
    "\u5206\u6790\u5df2\u53d6\u6d88": "Analysis cancelled",
    "\u5206\u6790\u5931\u8d25\uff0c\u8bf7\u68c0\u67e5\u8f93\u5165\u540e\u91cd\u8bd5\u3002": "Analysis failed. Review the input and retry.",
    "\u5206\u6790\u8fdb\u7a0b\u5931\u8d25": "Worker failed",
    "\u5b58\u50a8\u7684\u8f93\u5165\u6587\u4ef6\u672a\u901a\u8fc7\u5b8c\u6574\u6027\u6821\u9a8c\u3002": "Stored input failed its integrity check.",
    "\u5206\u6790\u8fdb\u7a0b\u88ab\u7ec8\u6b62\uff0c\u53ef\u80fd\u8fbe\u5230\u5185\u5b58\u9650\u5236\u3002\u8bf7\u7ba1\u7406\u5458\u68c0\u67e5\u8fdb\u7a0b\u6216\u5bb9\u5668\u7684\u5185\u5b58\u60c5\u51b5\uff0c\u5fc5\u8981\u65f6\u91cd\u542f\u5206\u6790\u670d\u52a1\u3002": "The analysis process was killed, possibly by a memory limit. The administrator should inspect worker/container memory and restart the worker if needed.",
    "\u7ed3\u679c\u6587\u4ef6\u5b8c\u6574\u6027\u6821\u9a8c\u5931\u8d25": "Artifact integrity failed",
    "\u5206\u6790\u8fdb\u7a0b\u65e0\u6cd5\u5b8c\u6210\u4efb\u52a1\uff0c\u8bf7\u91cd\u8bd5\u6216\u8054\u7cfb\u7ba1\u7406\u5458\u3002": "The worker could not complete this task. Retry or contact the administrator.",
    "\u5206\u6790\u5df2\u53d6\u6d88\u3002": "Analysis cancelled.",
    "\u5904\u7406\u6240\u9009\u8f93\u5165\u6216\u77e5\u8bc6\u56fe\u8c31\u65f6\u5206\u6790\u5931\u8d25\u3002": "Analysis failed while processing the selected input or knowledge graph.",
    "\u5206\u6790\u5df2\u8fbe\u5230\u8fd0\u884c\u65f6\u95f4\u4e0a\u9650": "Analysis time limit reached",
    "\u5355\u5316\u5408\u7269\u3001\u5355\u75be\u75c5\u7684\u786e\u5b9a\u6027\u6570\u503c\u5206\u6790\u8def\u5f84\u3002": "One compound, one disease, one deterministic numerical execution path.",
    "\u6b63\u5728\u6821\u9a8c\u6d4b\u91cf\u6570\u636e": "Validating measurements",
    "\u6b63\u5728\u6784\u5efa\u75be\u75c5\u52a0\u6743\u86cb\u767d\u7f51\u7edc": "Building the disease-weighted protein network",
    "\u6b63\u5728\u6392\u5e8f\u5019\u9009\u86cb\u767d": "Ranking candidate proteins",
    "\u5fc5\u987b\u63d0\u4f9b\u57fa\u56e0\u7b26\u53f7\u3001log2FC\u3001P \u503c\u548c FDR\u3002": "Gene Symbol, log2FC, P value and FDR are required.",
    "\u672a\u63d0\u4f9b\u86cb\u767d\u6d4b\u91cf\u6570\u636e\u3002": "No protein measurements were supplied.",
    "\u6bcf\u884c\u6d4b\u91cf\u6570\u636e\u90fd\u9700\u8981\u57fa\u56e0\u7b26\u53f7\u3002": "Every measurement needs a gene symbol.",
    "\u57fa\u56e0\u7b26\u53f7\u5fc5\u987b\u975e\u7a7a\u4e14\u552f\u4e00\u3002": "Gene symbols must be nonempty and unique.",
    "\u6d4b\u91cf\u6570\u636e\u5fc5\u987b\u4e3a\u6709\u9650\u6570\u503c\u3002": "Measurements must contain finite numeric values.",
    "\u8d1f\u5bf9\u6570\u6982\u7387\u5fc5\u987b\u975e\u8d1f\u3002": "Negative-log probabilities must be nonnegative.",
    "\u5f53\u524d\u77e5\u8bc6\u56fe\u8c31\u5feb\u7167\u4e0d\u5305\u542b\u6240\u9009\u75be\u75c5\u3002": "The selected disease is absent from this KG snapshot.",
    "\u6ca1\u6709\u86cb\u767d\u540c\u65f6\u6ee1\u8db3\u70ed\u7a33\u5b9a\u6027\u9608\u503c\u548c\u56fe\u8c31\u8986\u76d6\u8981\u6c42\uff0c\u8bf7\u68c0\u67e5\u9608\u503c\u53ca\u57fa\u56e0\u7b26\u53f7\u3002": "No proteins pass both the thermal thresholds and KG coverage. Review thresholds and gene symbols.",
    "PageRank \u672a\u6536\u655b\uff0c\u672a\u751f\u6210\u6392\u5e8f\u7ed3\u679c\u3002": "PageRank did not converge; no ranking was published.",
    "\u7edd\u5bf9 log2FC \u9608\u503c\u5fc5\u987b\u4e3a\u6709\u9650\u975e\u8d1f\u6570\u3002": "Absolute log2FC cutoff must be finite and nonnegative.",
    "FDR \u9608\u503c\u5fc5\u987b\u5728 (0, 1] \u5185\u3002": "FDR cutoff must be in (0, 1].",
    "\u5019\u9009\u6570\u91cf\u5fc5\u987b\u4e3a\u6b63\u6574\u6570\u3002": "Candidate budget must be a positive integer.",
    "\u672a\u77e5\u5171\u8bc6\u65b9\u6cd5\u3002": "Unknown consensus method.",
    "\u6b63\u5728\u7b49\u5f85\u5206\u6790\u8fdb\u7a0b": "Waiting for a worker"
}

def translate_system_messages(apps, schema_editor):
    Job = apps.get_model('discovery', 'Job')
    records = Job.objects.using(schema_editor.connection.alias)
    for old, new in MESSAGES.items():
        records.filter(stage=old).update(stage=new)
        records.filter(error_message=old).update(error_message=new)

class Migration(migrations.Migration):
    dependencies = [('discovery', '0003_alter_event_options_alter_job_options_and_more')]
    operations = [
        migrations.AlterModelOptions(name='upload', options={'verbose_name':'Upload','verbose_name_plural':'Uploads'}),
        migrations.AlterModelOptions(name='job', options={'verbose_name':'Analysis task','verbose_name_plural':'Analysis tasks'}),
        migrations.AlterModelOptions(name='event', options={'ordering':['-created'],'verbose_name':'Audit event','verbose_name_plural':'Audit events'}),
        migrations.RunPython(translate_system_messages, migrations.RunPython.noop),
    ]
