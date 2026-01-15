import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, classification_report
from sklearn.preprocessing import label_binarize

def get_lightgbm_model(problem_type, random_state=42):
    """
    Retorna una instancia de LightGBM configurada como en el Paper (DART).
    """
    import lightgbm as lgb
    
    if problem_type == 'binary':
        clf = lgb.LGBMClassifier(
            boosting_type='dart',
            n_estimators=500,
            learning_rate=0.001,
            objective='binary',
            metric='auc',  # O binary_logloss
            is_unbalance=True, # Importante por el desbalance
            random_state=random_state,
            verbose=-1
        )
    else:
        clf = lgb.LGBMClassifier(
            boosting_type='dart',
            n_estimators=500,
            learning_rate=0.001,
            objective='multiclass',
            num_class=5,
            metric='multi_logloss',
            class_weight='balanced', # Equivalente a is_unbalance para multi
            random_state=random_state,
            verbose=-1
        )
    return clf

def train_and_evaluate(model, X_train, y_train, X_val, y_val, problem_type, feature_names, model_name="model"):
    """
    Función Universal de Entrenamiento y Evaluación.
    """
    # 1. Entrenar
    # LightGBM maneja categorías si se le pasa el tipo 'category', 
    # pero aquí asumimos que X ya viene preprocesado o el modelo lo maneja.
    model.fit(X_train, y_train)
    
    # 2. Predecir
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)
    
    # 3. Métricas
    acc = accuracy_score(y_val, y_pred)
    
    # AUPRC (Manejo robusto Binario vs Multi)
    if problem_type == 'binary':
        pos_probs = y_prob[:, 1]
        auprc = average_precision_score(y_val, pos_probs)
    else:
        # Weighted AUPRC para multiclase
        classes = model.classes_
        y_val_bin = label_binarize(y_val, classes=classes)
        auprc = average_precision_score(y_val_bin, y_prob, average="weighted")
        
    # 4. Matriz de Confusión (Visualización)
    cm = confusion_matrix(y_val, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Confusion Matrix: {model_name}\nAcc: {acc:.3f} | AUPRC: {auprc:.3f}')
    plt.ylabel('Real')
    plt.xlabel('Predicho')
    # Guardar imagen temporalmente o mostrar
    plt.show() 
    
    # 5. Retornar diccionario de resultados
    return {
        "model": model,
        "accuracy": acc,
        "auprc": auprc,
        "features_used": feature_names
    }

def save_model(model, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)
    print(f"Modelo guardado en: {output_path}")