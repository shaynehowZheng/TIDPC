from django.contrib import admin
from .models import Upload,Job,Event

class ReadOnlyAdmin(admin.ModelAdmin):
    actions=None
    def has_add_permission(self,request): return False
    def has_change_permission(self,request,obj=None): return False
    def has_delete_permission(self,request,obj=None): return False
    def get_readonly_fields(self,request,obj=None):
        return [field.name for field in self.model._meta.fields]

@admin.register(Upload)
class UploadAdmin(ReadOnlyAdmin):
    list_display=['original_name','visitor','size','created','expires','deleted']
    search_fields=['original_name','sha256','=visitor']
    list_filter=['created','deleted']
    list_per_page=30

@admin.register(Job)
class JobAdmin(ReadOnlyAdmin):
    list_display=['id','visitor','disease_name','status','stage','created','finished','files_deleted']
    list_filter=['status','created']
    search_fields=['=id','=visitor','disease_name','upload__original_name']
    list_per_page=30

@admin.register(Event)
class EventAdmin(ReadOnlyAdmin):
    list_display=['created','visitor','kind','job','upload']
    list_filter=['kind','created']
    search_fields=['=visitor','=job__id','upload__original_name']
    list_per_page=50

admin.site.site_header='TIDPC Administrator'
admin.site.site_title='TIDPC administration'
admin.site.index_title='Visits, uploads and analyses'
