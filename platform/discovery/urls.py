from django.urls import path
from . import views
urlpatterns=[
    path('health/',views.health,name='health'),
    path('example.csv',views.example_download,name='example_download'),
    path('',views.home,name='home'),
    path('uploads/<uuid:pk>/',views.configure,name='configure'),
    path('jobs/',views.jobs,name='jobs'),
    path('jobs/<uuid:pk>/',views.job_detail,name='job'),
    path('jobs/<uuid:pk>/network/',views.job_network,name='job_network'),
    path('jobs/<uuid:pk>/status/',views.job_status,name='job_status'),
    path('jobs/<uuid:pk>/cancel/',views.cancel,name='cancel'),
    path('jobs/<uuid:pk>/retry/',views.retry,name='retry'),
    path('jobs/<uuid:pk>/files/<str:name>/',views.download,name='download'),
]
