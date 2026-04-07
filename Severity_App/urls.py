"""finace_distress URL Configuration

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/3.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from application import views
from django.conf import settings
from django.conf.urls.static import static

"""finace_distress URL Configuration"""

from django.contrib import admin
from django.urls import path
from application import views
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    # Basic Pages
    path('', views.home, name='home'),
    path('about/', views.about, name='about'),
    path('api/about-content/', views.api_about_content, name='api_about_content'),

    # Authentication
    path('register/', views.register, name='register'),
    
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),

    # Data Handling
    path('upload/', views.Upload_data, name='upload'),
    path('split/', views.Split_data, name='split'),

    # Model Training
    path('train-rf/', views.train_rf_view, name='train_rf'),
    path('train-xgb/', views.train_xgb_view, name='train_xgboost'),
    path('train-dt/', views.train_dt_view, name='train_dt'),
     path('train-dt/', views.train_dt_view, name='train_dt'),
    path('train-lca/', views.train_lca_view, name='train_lca'),

  
    path('evaluation/', views.performance_summary_view, name='evaluation'),


    # Prediction
    path('predict/', views.predict_view, name='predict'),
    path('api/latest-prediction/', views.api_latest_prediction, name='api_latest_prediction'),

]

# Serve static files during development
urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)



