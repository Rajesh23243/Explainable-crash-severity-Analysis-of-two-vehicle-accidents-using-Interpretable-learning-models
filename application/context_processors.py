# application/context_processors.py
from django.urls import reverse, NoReverseMatch

def routes_context(request):
    """
    Resolve the canonical route names used by front-end JS.
    Missing routes become empty strings so templates never fail.
    """
    names = [
        'home', 'about', 'register', 'login', 'logout',
        'upload', 'split', 'train_rf', 'train_xgboost', 'train_dt', 'train_lca',
        'predict', 'evaluation'
    ]
    routes = {}
    for name in names:
        try:
            routes[name] = reverse(name)
        except NoReverseMatch:
            routes[name] = ""  # safe fallback for JS
    return {'ROUTES': routes}
