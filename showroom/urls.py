from django.urls import path

from . import views

app_name = 'showroom'

urlpatterns = [
    path('', views.home, name='home'),
    path('bikes/<slug:slug>/', views.bike_detail, name='bike_detail'),
]
