import numpy as np
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, log_loss, average_precision_score

def calculate_aic(n, log_likelihood, k):
    """
    Calcula el Criterio de Información de Akaike (AIC).
    AIC = 2k - 2ln(L)
    n: número de observaciones
    log_likelihood: log-verosimilitud del modelo
    k: número de parámetros (features + intercepto)
    """
    return 2 * k - 2 * log_likelihood

def run_rfecv_selector(model_name, estimator, X_train, y_train, X_test, y_test, cv_folds=5):
    """
    Ejecuta la selección recursiva (RFECV) para un estimador dado, 
    re-entrena y calcula métricas (Acc, AIC, AUPRC).
    """
    print(f"--> [Tutor Logic] Ejecutando RFECV con {model_name}...")
    
    # 1. Selección de Características con Validación Cruzada
    selector = RFECV(
        estimator=estimator, 
        step=1, 
        cv=StratifiedKFold(cv_folds), 
        scoring='accuracy', 
        n_jobs=-1
    )
    selector.fit(X_train, y_train)
    
    # 2. Extraer features seleccionadas
    # Si X es DataFrame, usamos nombres; si es numpy, usamos índices
    if hasattr(X_train, 'columns'):
        feature_names = X_train.columns
        selected_features = list(feature_names[selector.support_])
    else:
        selected_features = [i for i, x in enumerate(selector.support_) if x]

    n_features = len(selected_features)
    
    if n_features == 0:
        print(f"   [Warning] {model_name} no seleccionó ninguna característica.")
        return None

    # 3. Re-entrenar modelo final solo con features seleccionadas
    # Filtramos las columnas (soporta tanto pandas DF como numpy array)
    if hasattr(X_train, 'iloc'):
        X_tr_sel = X_train.iloc[:, selector.support_]
        X_te_sel = X_test.iloc[:, selector.support_]
    else:
        X_tr_sel = X_train[:, selector.support_]
        X_te_sel = X_test[:, selector.support_]
    
    estimator.fit(X_tr_sel, y_train)
    
    # 4. Calcular Métricas
    y_pred = estimator.predict(X_te_sel)
    acc = accuracy_score(y_test, y_pred)
    
    # Probabilidad para AIC y AUPRC
    try:
        if hasattr(estimator, "predict_proba"):
            y_prob = estimator.predict_proba(X_te_sel)
            # Log Likelihood = - (log_loss * N)
            ll = -log_loss(y_test, y_prob) * len(y_test)
            
            # AUPRC (Manejo binario vs multi)
            if y_prob.shape[1] == 2:
                auprc = average_precision_score(y_test, y_prob[:, 1])
            else:
                auprc = average_precision_score(y_test, y_prob, average="weighted")
        else:
            # Fallback para modelos sin predict_proba (raro con la config actual)
            ll = -1e9
            auprc = 0.0
    except Exception as e:
        print(f"   [Warning] Error calculando probabilidades para {model_name}: {e}")
        ll = -1e9
        auprc = 0.0

    # AIC calculation
    # k = features + 1 (intercepto/bias)
    aic = calculate_aic(len(y_test), ll, n_features + 1)
    
    print(f"   ✓ Finalizado: {n_features} features | Acc: {acc:.4f} | AIC: {aic:.2f}")

    return {
        "features": selected_features,
        "n_features": n_features,
        "metrics": {
            "accuracy": acc,
            "aic": aic,
            "auprc": auprc
        }
    }

def run_tutor_pipeline(X_train, y_train, X_test, y_test, random_state=42):
    """
    Orquestador principal: Ejecuta la lógica del tutor sobre LR, SVM y RF.
    Retorna un diccionario con los resultados de los tres modelos.
    """
    
    # Definición de modelos base (Adaptados para clasificación)
    estimators = {
        "tutor_lr": LogisticRegression(max_iter=2000, random_state=random_state),
        "tutor_svm": SVC(kernel="linear", probability=True, random_state=random_state), # Kernel lineal obligatorio para RFE
        "tutor_rf": RandomForestClassifier(n_estimators=100, random_state=random_state)
    }
    
    results = {}
    
    for name, model in estimators.items():
        res = run_rfecv_selector(name, model, X_train, y_train, X_test, y_test)
        if res:
            results[name] = res
            
    return results