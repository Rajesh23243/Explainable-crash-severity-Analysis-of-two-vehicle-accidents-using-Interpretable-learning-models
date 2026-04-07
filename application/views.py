from django.shortcuts import render,redirect
from django.contrib.auth.models import User
from django.contrib import messages
from django.contrib.auth import login ,logout,authenticate
from django.core.files.storage import default_storage


import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import os
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import GaussianNB
import os
import joblib
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.http import JsonResponse, HttpResponseBadRequest
from django.views.decorators.http import require_http_methods
import json
from django.views.decorators.http import require_GET, require_POST


# Required for plotting
import matplotlib.pyplot as plt
import seaborn as sns

# Declare label list (used in your classification report & confusion matrix)
labels = ['Minor Injury', 'Property Damage Only','Serious Injury','Fatal Injury']

# Create your views here.
def home(request):
    return render(request,'Home.html')

from django.shortcuts import render

def about(request):
    return render(request, 'about.html')

@require_GET
def api_about_content(request):
    """
    Return the about inner HTML as JSON so client-side poller can replace it.
    The partial template should contain only the content inside #about-content.
    """
    try:
        # Render the same partial the page uses (templates/partials/_about_content.html)
        html = render_to_string('partials/_about_content.html', request=request)
    except Exception as e:
        # If the partial cannot be found, return an error so you can debug
        raise Http404("About partial not found: " + str(e))

    # make a simple content hash server-side
    content_hash = str(abs(hash(html)) % (10**16))
    return JsonResponse({
        'html': html,
        'contentHash': content_hash,
        'updatedAt': timezone.now().isoformat()
    })


# Path to uploaded logo file (server local path)
LOGO_PATH = "/mnt/data/cad5990b-fe76-4bcc-8432-a12c7a3dea2d.png"

def register(request):
    """
    Supports:
      - normal POST form submissions -> redirects + django messages
      - AJAX/JSON POST -> returns JsonResponse
    """
    if request.method == "GET":
        return render(request, "register.html", {"logo_url": LOGO_PATH})

    # POST
    # Accept either JSON body (AJAX) or standard form POST
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except Exception:
        payload = request.POST.dict()

    first_name = payload.get("name", "").strip()
    email = payload.get("email", "").strip()
    username = payload.get("username", "").strip()
    password = payload.get("password", "")
    confirmation_password = payload.get("cnfm_password", "")
    select_user = payload.get("role", "user")
    is_staff_flag = True if select_user == "admin" else False

    # Basic validation
    if not first_name or not email or not username or not password:
        msg = "Please fill all required fields."
        if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
            return JsonResponse({"success": False, "message": msg}, status=400)
        messages.error(request, msg)
        return redirect("register")

    if password != confirmation_password:
        msg = "Passwords do not match."
        if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
            return JsonResponse({"success": False, "message": msg}, status=400)
        messages.error(request, msg)
        return redirect("register")

    # Unique checks
    if User.objects.filter(username=username).exists():
        msg = "Username already exists, please choose a different one."
        if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
            return JsonResponse({"success": False, "message": msg}, status=400)
        messages.error(request, msg)
        return redirect("register")

    if User.objects.filter(email=email).exists():
        msg = "Email already exists, please choose a different one."
        if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
            return JsonResponse({"success": False, "message": msg}, status=400)
        messages.error(request, msg)
        return redirect("register")

    # Create user
    user = User.objects.create_user(
        username=username,
        password=password,
        email=email,
        first_name=first_name,
    )
    # set staff flag if admin selected
    user.is_staff = is_staff_flag
    user.save()

    # If AJAX, return JSON success
    if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
        return JsonResponse({"success": True, "message": "Registration successful. You can now log in."})

    # Normal flow
    messages.success(request, "Registration successful. Please log in.")
    return redirect("login")


@require_http_methods(["GET", "POST"])
def login_view(request):
    """
    Real-time login:
      - Normal POST → redirects with messages
      - AJAX/JSON POST → returns JSON {success, message}
      - GET → renders login page with logo_url
    """
    # GET request → render login page
    if request.method == "GET":
        return render(request, "login.html", {"logo_url": LOGO_PATH})

    # POST request → detect JSON or normal form
    try:
        payload = json.loads(request.body.decode("utf-8"))
        is_json = True
    except Exception:
        payload = request.POST.dict()
        is_json = False

    username = payload.get("username", "").strip()
    password = payload.get("password", "")

    # Validate fields
    if not username or not password:
        msg = "Please enter both username and password."
        if is_json or request.headers.get("x-requested-with") == "XMLHttpRequest":
            return JsonResponse({"success": False, "message": msg}, status=400)

        messages.error(request, msg)
        return redirect("login")

    # Authenticate user
    user = authenticate(username=username, password=password)

    if user is not None:
        # Django login
        login(request, user)

        # AJAX success
        if is_json or request.headers.get("x-requested-with") == "XMLHttpRequest":
            return JsonResponse({"success": True, "message": "Login successful."})

        # Normal success
        messages.success(request, "Login successful.")
        return redirect("/")

    else:
        # Invalid credentials
        msg = "Invalid username or password."

        if is_json or request.headers.get("x-requested-with") == "XMLHttpRequest":
            return JsonResponse({"success": False, "message": msg}, status=400)

        messages.error(request, msg)
        return redirect("login")


@require_http_methods(["POST", "GET"])
def logout_view(request):
    """
    Logout and redirect to login page. If called via AJAX we still return JSON success.
    """
    logout(request)
    if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
        return JsonResponse({"success": True, "message": "Logged out."})
    return redirect("login")

# your_app/views.py
from django.http import JsonResponse
from django.template.loader import render_to_string
from django.utils import timezone

def api_latest_prediction(request):
    """
    Return latest prediction block as JSON.
    Expected response: { "html": "<div>...</div>", "updatedAt": "..." }
    You should replace the placeholder logic with your real prediction retrieval.
    """
    # TODO: Replace this with your actual prediction retrieval logic
    # e.g. latest_prediction_html = get_latest_prediction_html_from_db_or_cache()
    # For now we'll render a template partial or use a placeholder string.

    # Option A: if you have a partial template 'partials/prediction_partial.html'
    #   latest_html = render_to_string('partials/prediction_partial.html', {'predict': your_prediction_data})

    # Option B: simple placeholder
    latest_html = "<div style='padding:10px'>No live prediction available at the moment.</div>"

    payload = {
        "html": latest_html,
        "updatedAt": timezone.now().isoformat()
    }
    return JsonResponse(payload)



import os

# Ensure 'static/images' directory exists
os.makedirs(os.path.join('static', 'images'), exist_ok=True)
chart_path = os.path.join('static', 'images', 'performance_chart.png')


from django.shortcuts import render
from django.core.files.storage import default_storage
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

# Global variables
X = y = df = None
le = LabelEncoder()
labels = ['Minor Injury', 'Property Damage Only','Serious Injury','Fatal Injury']

# ----------------- UPLOAD FUNCTION -----------------
def Upload_data(request):
    load = True
    global df, df_encoded

    if request.method == 'POST' and request.FILES.get('file'):
        uploaded_file = request.FILES['file']
        file_path = default_storage.save(uploaded_file.name, uploaded_file)

        # Read dataset
        df = pd.read_csv(default_storage.path(file_path), low_memory=False)

        # Copy for display (original values)
        df_display = df.copy()

        # Handle missing values
        missing_count = df.isnull().sum().sum()
        if missing_count > 0:
            df = df.dropna()
            df_display = df_display.loc[df.index]

        # Handle duplicates
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            df = df.drop_duplicates()
            df_display = df_display.loc[df.index]

        # Create encoded version for ML
        df_encoded = df.copy()
        le = LabelEncoder()

        for col in df_encoded.select_dtypes(include=['object']).columns:
            df_encoded[col] = le.fit_transform(df_encoded[col])

        # Delete uploaded file
        default_storage.delete(file_path)

        # Show ORIGINAL dataset (not encoded)
        outdata = df_display.head(100)

        return render(request, 'prediction.html', {
            'predict': outdata.to_html(classes='table table-striped'),
            'missing': missing_count,
            'duplicates': duplicate_count
        })

    return render(request, 'prediction.html', {'upload': load})

#from sklearn.model_selection import train_test_split

def Split_data(request):
    global df_encoded, x_train, x_test, y_train, y_test

    if df_encoded is not None:
        # Use ENCODED data (not original)
        X = df_encoded.drop('Crash_severity', axis=1)
        y = df_encoded['Crash_severity']

        x_train, x_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

        outdata = x_train.head(10)

        return render(request, 'prediction.html', {
            'split': outdata.to_html(classes='table table-striped'),
            'train_shape': x_train.shape,
            'test_shape': x_test.shape
        })

    return render(request, 'prediction.html', {'error': 'No dataset uploaded yet'})




precision = []
recall = []
fscore = []
accuracy = []
#function to calculate various metrics such as accuracy, precision etc
def calculateMetrics(algorithm, testY,predict):
    labels = ['Minor Injury', 'Property Damage Only','Serious Injury','Fatal Injury']
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100 
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    print(algorithm+' Accuracy    : '+str(a))
    print(algorithm+' Precision   : '+str(p))
    print(algorithm+' Recall      : '+str(r))
    print(algorithm+' FSCORE      : '+str(f))
    report=classification_report(predict, testY,target_names=labels)
    print('\n',algorithm+" classification report\n",report)
    conf_matrix = confusion_matrix(testY, predict) 
    plt.figure(figsize =(5, 5)) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="Blues" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()
        
        
from sklearn.ensemble import RandomForestClassifier
import os
import joblib
from django.shortcuts import render

def train_rf_view(request):
    global x_train, x_test, y_train, y_test

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    os.makedirs("model", exist_ok=True)
    model_path = "model/rf_classifier.pkl"

    # Load or Train Random Forest
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ Random Forest model loaded successfully.")
    else:
        print("❌ Random Forest model not found. Training new one...")
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(x_train, y_train)
        joblib.dump(model, model_path)
        print("✅ Random Forest model trained and saved successfully.")

    # Predict & Evaluate
    y_pred = model.predict(x_test)
    calculateMetrics("RandomForest", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'Random Forest',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })


# -----------------------------
# XGBoost View
def train_xgb_view(request):
    global x_train, x_test, y_train, y_test

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    os.makedirs("model", exist_ok=True)
    model_path = "model/xgb_classifier.pkl"

    # Load or Train XGBoost
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ XGBoost model loaded successfully.")
    else:
        print("❌ XGBoost model not found. Training new one...")
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        model.fit(x_train, y_train)
        joblib.dump(model, model_path)
        print("✅ XGBoost model trained and saved successfully.")

    # Predict & Evaluate
    y_pred = model.predict(x_test)
    calculateMetrics("XGBoost", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'XGBoost',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })



from sklearn.tree import DecisionTreeClassifier
import os
import joblib
from django.shortcuts import render

def train_dt_view(request):
    global x_train, x_test, y_train, y_test

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    os.makedirs("model", exist_ok=True)
    model_path = "model/decision_tree.pkl"

    # Load or Train Decision Tree
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ Decision Tree model loaded successfully.")
    else:
        print("❌ Decision Tree model not found. Training new one...")
        model = DecisionTreeClassifier(random_state=42)
        model.fit(x_train, y_train)
        joblib.dump(model, model_path)
        print("✅ Decision Tree model trained and saved successfully.")

    # Predict & Evaluate
    y_pred = model.predict(x_test)
    calculateMetrics("Decision Tree", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'Decision Tree',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })

from sklearn.tree import DecisionTreeClassifier
import os
import joblib
from django.shortcuts import render

def train_dt_view(request):
    global x_train, x_test, y_train, y_test
    global accuracy, precision, recall, fscore

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    os.makedirs("model", exist_ok=True)   # ✅ Fixed typo
    model_path = "model/decision_tree.pkl"

    # Load or Train Decision Tree
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✅ Decision Tree model loaded successfully.")
    else:
        print("❌ Decision Tree model not found. Training new one...")
        model = DecisionTreeClassifier(random_state=42)
        model.fit(x_train, y_train)
        joblib.dump(model, model_path)
        print("✅ Decision Tree model trained and saved successfully.")

    # Predict & Evaluate
    y_pred = model.predict(x_test)
    calculateMetrics("Decision Tree", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'Decision Tree',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
   })

# views.py (add or replace in your Django views file)

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import OneHotEncoder
import os
import joblib
import numpy as np
from django.shortcuts import render

def train_lca_view(request):
    global x_train, x_test, y_train, y_test
    global accuracy, precision, recall, fscore

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    os.makedirs("model", exist_ok=True)
    model_path = "model/lca_model.pkl"
    encoder_path = "model/lca_onehot_encoder.pkl"

    # --- One-hot encode categorical features (fit on training set) ---
    # If you already use numeric features only, adapt/remove OneHotEncoder accordingly.
    try:
        if os.path.exists(encoder_path):
            ohe = joblib.load(encoder_path)
            print("✅ OneHotEncoder loaded.")
        else:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
            ohe.fit(x_train)   # expects a pandas DataFrame or 2D array of columns
            joblib.dump(ohe, encoder_path)
            print("✅ OneHotEncoder fitted and saved.")
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Encoder error: {e}'})

    # transform features
    X_train_enc = ohe.transform(x_train)
    X_test_enc = ohe.transform(x_test)

    # --- Fit or load the mixture model (LCA approximation) ---
    # You can change n_components to desired number of latent classes (e.g., 3,4,5)
    n_components = 4
    try:
        if os.path.exists(model_path):
            lca_model = joblib.load(model_path)
            print("✅ LCA (mixture) model loaded successfully.")
        else:
            lca_model = GaussianMixture(n_components=n_components, random_state=42, covariance_type='diag', max_iter=200)
            lca_model.fit(X_train_enc)
            joblib.dump(lca_model, model_path)
            print("✅ LCA (mixture) model trained and saved successfully.")
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'LCA model error: {e}'})

    # --- Get cluster assignments ---
    train_clusters = lca_model.predict(X_train_enc)  # labels 0..n_components-1
    test_clusters = lca_model.predict(X_test_enc)

    # --- Map clusters -> most common severity label in training set (majority vote) ---
    # Assumes y_train is textual labels (e.g., 'Minor Injury', 'Fatal Injury', etc.)
    cluster_to_label = {}
    for c in range(n_components):
        mask = (train_clusters == c)
        if mask.sum() == 0:
            cluster_to_label[c] = y_train.mode()[0]  # fallback to most common label
        else:
            # most frequent label in this cluster
            cluster_to_label[c] = y_train[mask].mode().iloc[0]

    # Build predicted labels for test set by mapping cluster -> label
    y_pred = np.array([cluster_to_label[c] for c in test_clusters])

    # --- Evaluate using your calculateMetrics function ---
    # calculateMetrics(name, y_pred, y_true) - keeps your original eval pipeline
    calculateMetrics("LCA (Mixture Model)", y_pred, y_test)

    # Optional: cluster counts & mapping to display
    cluster_counts = {int(c): int((test_clusters == c).sum()) for c in range(n_components)}

    return render(request, 'prediction.html', {
        'algorithm': 'Latent Class Analysis (GaussianMixture approx)',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%",
        'cluster_mapping': cluster_to_label,
        'cluster_counts': cluster_counts
    })

# Global metrics (must be filled when each model is trained/evaluated)
accuracy = []
precision = []
recall = []
fscore = []

def performance_summary_view(request):
    global accuracy, precision, recall, fscore

    algorithm_names = ["rf_classifier", "xgb_classifier", "decision_tree","LDA"]

    # Ensure all models have been evaluated
    if len(accuracy) < len(algorithm_names):
        return render(request, 'prediction.html', {
            'error': '❌ Not all models have been evaluated yet.'
        })

    # Create table
    columns = ["Algorithm Name", "Precision", "Recall", "F1 Score", "Accuracy"]
    values = []
    for i in range(len(algorithm_names)):
        values.append([
            algorithm_names[i],
            round(precision[i], 2),
            round(recall[i], 2),
            round(fscore[i], 2),
            round(accuracy[i], 2)
        ])

    temp = pd.DataFrame(values, columns=columns)

    # Save plots in static/images
    static_images_dir = os.path.join('static', 'images')
    os.makedirs(static_images_dir, exist_ok=True)

    chart_path = os.path.join(static_images_dir, 'performance_chart.png')
    pie_path = os.path.join(static_images_dir, 'accuracy_pie.png')

    # --- 📊 Bar charts (Precision, Recall, F1, Accuracy) ---
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle("Performance Metrics of Different Models", fontsize=16, color="black")

    axs[0, 0].bar(temp["Algorithm Name"], temp["Precision"], color='skyblue')
    axs[0, 0].set_title("Precision", color="black")
    axs[0, 0].tick_params(axis='x', rotation=15)

    axs[0, 1].bar(temp["Algorithm Name"], temp["Recall"], color='orange')
    axs[0, 1].set_title("Recall", color="black")
    axs[0, 1].tick_params(axis='x', rotation=15)

    axs[1, 0].bar(temp["Algorithm Name"], temp["F1 Score"], color='green')
    axs[1, 0].set_title("F1 Score", color="black")
    axs[1, 0].tick_params(axis='x', rotation=15)

    axs[1, 1].bar(temp["Algorithm Name"], temp["Accuracy"], color='purple')
    axs[1, 1].set_title("Accuracy", color="black")
    axs[1, 1].tick_params(axis='x', rotation=15)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(chart_path)
    plt.close()

    # --- 📊 Pie chart for Accuracy comparison ---
    plt.figure(figsize=(6,6))
    plt.pie(
        temp["Accuracy"], 
        labels=temp["Algorithm Name"], 
        autopct='%1.1f%%', 
        startangle=140
    )
    plt.title("Accuracy Distribution Across Models", fontsize=14, color="black")
    plt.savefig(pie_path)
    plt.close()

    return render(request, 'prediction.html', {
        'table': temp.to_html(classes='table table-bordered table-hover', index=False),
        'chart_url': '/static/images/performance_chart.png',
        'pie_url': '/static/images/accuracy_pie.png'
    })

from django.shortcuts import render
from django.core.files.storage import default_storage
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder

def predict_view(request):
    if request.method == 'POST' and request.FILES.get('file'):

        # Step 1: Save and read uploaded test file
        uploaded_file = request.FILES['file']
        file_path = default_storage.save(uploaded_file.name, uploaded_file)
        test = pd.read_csv(default_storage.path(file_path), low_memory=False)
        default_storage.delete(file_path)

        # Step 2: Clean column names
        test.columns = test.columns.str.strip()

        # Step 3: Keep copy for display (with string values)
        display_df = test.copy()

        # Step 4: Remove target column if present
        target_col = "Crash_severity"
        if target_col in test.columns:
            test = test.drop(columns=[target_col])
            display_df = display_df.drop(columns=[target_col])

        # Step 5: Handle missing values
        if test.isnull().sum().sum() > 0:
            test = test.dropna()
            display_df = display_df.loc[test.index]

        # Step 6: Handle duplicates
        if test.duplicated().sum() > 0:
            test = test.drop_duplicates()
            display_df = display_df.loc[test.index]

        # Step 7: Encode categorical columns (only for model)
        for col in test.select_dtypes(include=["object"]).columns:
            test[col] = LabelEncoder().fit_transform(test[col])

        # Step 8: Load trained model
        model_path = "model/xgb_classifier.pkl"
        if not os.path.exists(model_path):
            return render(request, "prediction.html", {
                "error": "❌ Trained XGBoost model not found. Please train the model first."
            })

        xgb_model = joblib.load(model_path)

        # Step 9: Align test columns with training features
        test_features = test.reindex(columns=xgb_model.feature_names_in_, fill_value=0)

        # Step 10: Predict
        pred = xgb_model.predict(test_features)

        # Step 11: Convert predictions to labels
        labels = {
            0: 'Minor Injury',
            1: 'Property Damage Only',
            2: 'Serious Injury',
            3: 'Fatal Injury'
        }

        pred_mapped = [labels.get(p, "Unknown") for p in pred]

        # Step 12: Add predictions to DISPLAY dataframe
        display_df['Prediction'] = pred_mapped

        # Step 13: Show results
        return render(request, "prediction.html", {
            "predict": display_df.head(100).to_html(classes="table table-bordered", index=False)
        })

    return render(request, "prediction.html", {"test": True})


