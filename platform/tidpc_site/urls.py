from django.contrib import admin
from django.urls import include,path
urlpatterns=[path('admin/',admin.site.urls),path('',include('discovery.urls'))]
handler404='discovery.views.not_found'
handler500='discovery.views.server_error'
