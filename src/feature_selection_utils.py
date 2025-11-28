import pandas as pd
import numpy as np
import sys
import os
import json
import warnings

# Modelos y Preprocesamiento
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, accuracy_score, average_precision_score, roc_auc_score
from sklearn.preprocessing import label_binarize

# Selectores
from sklearn.feature_selection import RFE, SequentialFeatureSelector, SelectFromModel
from sklearn.ensemble import RandomForestClassifier

# Librerías externas
from boruta import BorutaPy
from sklearn_genetic import GAFeatureSelectionCV

warnings.filterwarnings('ignore')

DATA_PATH = '../data/dataset_PSYCHE-D_Obj.csv'
OUTPUT_PATH = '../features/feature_sets.json'
RANDOM_STATE = 42

# Asegurar que directorio de salida existe
os.makedirs('../features', exist_ok=True)

def calculate_metrics(model, X_val, y_val, feature_count, problem_type='binary'):
    """
    Calcula AIC, AUPRC y Accuracy.
    Soporta cálculo real de AUPRC para Multiclase usando estrategia 'weighted'.
    """
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)
    
    # 1. Accuracy
    acc = accuracy_score(y_val, y_pred)
    
    # 2. AUPRC
    if problem_type == 'binary':
        # Caso binario estándar (clase positiva es la 1)
        # Protegemos contra casos donde solo haya 1 columna de proba (raro en sklearn pero posible)
        if y_prob.shape[1] == 2:
            probs_positive = y_prob[:, 1]
        else:
            probs_positive = y_prob[:, 1] if y_prob.shape[1] > 1 else y_prob.ravel()
            
        auprc = average_precision_score(y_val, probs_positive)
        ll = log_loss(y_val, y_prob)
        
    else:
        # Caso Multiclase (One-vs-Rest Weighted)
        try:
            # Binarizamos las etiquetas de validación según las clases que conoce el modelo
            # Ej: Si clases son [0, 1, 2], convierte 2 en [0, 0, 1]
            classes = model.classes_
            y_val_bin = label_binarize(y_val, classes=classes)
            
            # Calculamos AUPRC promedio ponderado por el soporte de cada clase
            auprc = average_precision_score(y_val_bin, y_prob, average="weighted")
            
        except Exception as e:
            print(f"Warning: No se pudo calcular AUPRC multiclase: {e}")
            auprc = 0.0
            
        ll = log_loss(y_val, y_prob)
        
    # 3. AIC 
    # k = número de features + 1 (intercepto)
    k = feature_count + 1
    N = len(y_val)
    aic = 2 * k + 2 * N * ll 
    
    return {"accuracy": acc, "auprc": auprc, "aic": aic, "n_features": feature_count}

def universal_evaluator(X_train, y_train, X_val, y_val, features_indices, problem_type='binary'):
    """
    Entrena una Regresión Logística con las features seleccionadas y devuelve métricas.
    """
    # Filtrar solo features seleccionadas
    X_tr_sel = X_train[:, features_indices] if isinstance(X_train, np.ndarray) else X_train.iloc[:, features_indices]
    X_val_sel = X_val[:, features_indices] if isinstance(X_val, np.ndarray) else X_val.iloc[:, features_indices]
    
    # Configurar Solver según problema
    if problem_type == 'binary':
        model = LogisticRegression(solver='liblinear', penalty='l2', C=1.0, random_state=42, max_iter=1000)
    else:
        model = LogisticRegression(solver='lbfgs', multi_class='multinomial', max_iter=1000, random_state=42)
        
    model.fit(X_tr_sel, y_train)
    
    return calculate_metrics(model, X_val_sel, y_val, len(features_indices), problem_type)


def preprocess_data_for_selectors(df, target_col):
    """
    Separa X e y, y aplica OneHotEncoding + Scaling a X.
    Retorna X transformado (numpy array) y los nombres de las features nuevas.
    """
    y = df[target_col]
    X = df.drop(columns=['y_bin', 'y_multi']) # Excluir targets
    
    # Identificar columnas
    cat_cols = X.select_dtypes(include=['object', 'category']).columns
    num_cols = X.select_dtypes(include=['number']).columns
    
    # Transformador
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ],
        verbose_feature_names_out=False # Esto evita prefijos largos si tu sklearn es reciente
    )
    
    X_processed = preprocessor.fit_transform(X)
    
    # Esto maneja automáticamente si cat_cols está vacío.
    try:
        new_feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        # Fallback para versiones muy viejas de sklearn (< 1.0)
        new_feature_names = num_cols.tolist() + \
                            (preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols).tolist() if len(cat_cols) > 0 else [])

    # Limpieza opcional: A veces sklearn agrega prefijos como 'num__' o 'cat__'
    new_feature_names = [name.split('__')[-1] for name in new_feature_names]
                        
    return X_processed, y, new_feature_names

def run_correlation_filter(X, feature_names, threshold=0.85):
    """
    Filtro de Fase 1: Elimina features colineales.
    Retorna: índices seleccionados, nombres seleccionados, X filtrado
    """
    print(f"  -> Ejecutando Filtro de Correlación (th={threshold})...")
    df_X = pd.DataFrame(X, columns=feature_names)
    corr_matrix = df_X.corr().abs()
    
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    
    selected_indices = [i for i, f in enumerate(feature_names) if f not in to_drop]
    selected_names = [f for f in feature_names if f not in to_drop]
    
    print(f"     Features reducidas de {len(feature_names)} a {len(selected_names)}")
    return selected_indices, selected_names

def run_lasso(X_train, y_train, feature_names, problem_type):
    """Selector L1 (Lasso)"""
    print("  -> Ejecutando Lasso (L1)...")
    if problem_type == 'binary':
        # LassoCV busca el mejor alpha automáticamente
        model = LassoCV(cv=5, random_state=RANDOM_STATE).fit(X_train, y_train)
        # SelectFromModel extrae los coeficientes no nulos
        selector = SelectFromModel(model, prefit=True)
    else:
        # Para multiclase usamos LogisticRegression con penalidad l1
        # (LassoCV no soporta multiclase nativo tan directo como LogReg con l1)
        base_lr = LogisticRegression(penalty='l1', solver='liblinear', multi_class='ovr', C=0.1, random_state=RANDOM_STATE)
        selector = SelectFromModel(base_lr).fit(X_train, y_train)
        
    mask = selector.get_support()
    return [feature_names[i] for i in range(len(feature_names)) if mask[i]]

def run_rfe(X_train, y_train, feature_names, n_features_to_select=10):
    """Recursive Feature Elimination"""
    print(f"  -> Ejecutando RFE (Top {n_features_to_select})...")
    # Usamos LogReg como estimador base para RFE
    estimator = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    selector = RFE(estimator, n_features_to_select=n_features_to_select, step=1)
    selector = selector.fit(X_train, y_train)
    
    mask = selector.support_
    return [feature_names[i] for i in range(len(feature_names)) if mask[i]]

def run_sfs(X_train, y_train, feature_names, n_features_to_select=10):
    """Forward Sequential Feature Selection"""
    print(f"  -> Ejecutando Forward SFS (Top {n_features_to_select})...")
    estimator = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    # direction='forward' es el estándar
    selector = SequentialFeatureSelector(estimator, n_features_to_select=n_features_to_select, direction='forward', cv=3)
    selector = selector.fit(X_train, y_train)
    
    mask = selector.get_support()
    return [feature_names[i] for i in range(len(feature_names)) if mask[i]]

def run_boruta(X_train, y_train, feature_names):
    """Boruta (Wrapper con Random Forest)"""
    print("  -> Ejecutando Boruta...")
    rf = RandomForestClassifier(n_jobs=-1, class_weight='balanced', max_depth=5, random_state=42)
    
    # IMPORTANTE: y_train.values.ravel() asegura formato numpy array 1D
    y_train_np = y_train.values.ravel() if hasattr(y_train, 'values') else y_train
    
    selector = BorutaPy(rf, n_estimators='auto', verbose=0, random_state=42)
    selector.fit(X_train, y_train_np) 
    
    mask = selector.support_
    return [feature_names[i] for i in range(len(feature_names)) if mask[i]]

def run_genetic(X_train, y_train, feature_names):
    """Algoritmos Genéticos (Compatible con sklearn-genetic estándar)"""
    print("  -> Ejecutando Algoritmo Genético (puede tardar)...")
    
    estimator = LogisticRegression(max_iter=500, solver='liblinear', random_state=RANDOM_STATE)
    
    # Configuración limpia para GAFeatureSelectionCV
    selector = GAFeatureSelectionCV(
        estimator,
        cv=3,
        verbose=0,
        scoring="accuracy",
        population_size=50,
        generations=10,
        crossover_probability=0.5,
        mutation_probability=0.2,
        n_jobs=-1
        # Se han eliminado: n_gen_no_change, caching, tournament_size
        # (Estos parámetros no existen en la versión estándar de GAFeatureSelectionCV)
    )
    
    selector = selector.fit(X_train, y_train)
    
    mask = selector.support_
    return [feature_names[i] for i in range(len(feature_names)) if mask[i]]