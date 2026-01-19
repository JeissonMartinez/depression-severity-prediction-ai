import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import joblib

# Modelos y Selectores
from sklearn.feature_selection import (RFECV, SequentialFeatureSelector, SelectKBest, 
                                       f_classif, mutual_info_classif, SelectFromModel)
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, 
                             log_loss, average_precision_score, roc_auc_score,
                             confusion_matrix, precision_recall_curve)
from sklearn.base import clone

# Intentar importar librerías avanzadas (Boruta, Genetic)
try:
    from boruta import BorutaPy
except ImportError:
    BorutaPy = None

try:
    from sklearn_genetic import GAFeatureSelectionCV
except ImportError:
    GeneticSelectionCV = None

class DepressionFeaturePipeline:
    def __init__(self, dictionary_df, experiment_name="depression_risk_v1"):
        """
        Inicializa el pipeline de competencia de selectores.
        :param dictionary_df: DataFrame del diccionario de características (para enriquecer el reporte).
        """
        self.meta_dict = dictionary_df.set_index('feature_name')
        self.experiment_name = experiment_name
        self.results = {}
        self.scaler = None
        self.best_model_info = None

    # =========================================================================
    # 1. PREPARACIÓN DE DATOS (Group Split & Scaling)
    # =========================================================================
    def prepare_data(self, df, target_col, group_col, test_size=0.2, random_state=42):
        """
        Divide y escala los datos respetando la integridad del participante.
        """
        print(f"\n[DATA PREP] Iniciando preparación para target: '{target_col}'")
        
        # Filtrar columnas numéricas (excluyendo metadatos)
        cols_exclude = [target_col, group_col, 'month', 'quarter', 
                        'phq9_cat_start', 'phq9_cat_end', 'phq9_score_start', 'phq9_score_end', 'phq9_cat_delta', 'phq9_change_direction']
        
        features = [c for c in df.columns if c not in cols_exclude and np.issubdtype(df[c].dtype, np.number)]
        
        X = df[features]
        y = df[target_col]
        groups = df[group_col]
        
        # *** CRÍTICO: ELIMINAR FILAS CON NaN ***
        null_counts = X.isnull().sum()
        total_nulls = null_counts.sum()
        
        if total_nulls > 0:
            print(f"[DATA PREP] Advertencia: {total_nulls} valores NaN encontrados. Eliminando filas...")
            # Eliminar filas con NaN manteniendo sincronización
            mask_valid = ~X.isnull().any(axis=1)
            X = X[mask_valid].reset_index(drop=True)
            y = y[mask_valid].reset_index(drop=True)
            groups = groups[mask_valid].reset_index(drop=True)
            print(f"[DATA PREP] Después de eliminar NaN: {len(X)} muestras restantes")

        # Group Split
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X, y, groups))

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Escalado (Fit solo en train)
        self.scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(self.scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(self.scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
        
        # Guardar escalador
        joblib.dump(self.scaler, f"scaler_{self.experiment_name}.pkl")
        print(f"[DATA PREP] Escalador guardado. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, groups.iloc[train_idx]

    # =========================================================================
    # 2. DEFINICIÓN DE SELECTORES (Engine)
    # =========================================================================
    
    def _run_lasso(self, X, y, **kwargs):
        # Lasso penaliza coeficientes a cero. Ideal para selección rala.
        # Usamos LogisticRegression con penalidad L1 (Lasso)
        print("   -> Ejecutando Lasso (L1)...")
        model = LogisticRegression(penalty='l1', solver='liblinear', C=0.1, class_weight='balanced', random_state=42)
        model.fit(X, y)
        selector = SelectFromModel(model, prefit=True)
        return X.columns[selector.get_support()].tolist()

    def _run_rfecv(self, X, y, **kwargs):
        print("   -> Ejecutando RFECV (Recursivo)...")
        # Usamos Random Forest para capturar no-linealidad
        est = RandomForestClassifier(n_estimators=50, max_depth=5, class_weight='balanced', n_jobs=-1, random_state=42)
        selector = RFECV(est, step=0.05, cv=3, scoring='balanced_accuracy', min_features_to_select=5, n_jobs=-1)
        selector.fit(X, y)
        return X.columns[selector.support_].tolist()

    def _run_sfs(self, X, y, **kwargs):
        print("   -> Ejecutando SFS (Sequential Forward Selection)...")
        # SFS es lento, usamos un estimador ligero (KNN o LogReg simple)
        est = LogisticRegression(solver='liblinear', class_weight='balanced')
        # Seleccionamos fijo 20 features para no eternizar, o 'auto' si sklearn nueva versión
        selector = SequentialFeatureSelector(est, n_features_to_select=20, direction='forward', scoring='balanced_accuracy', n_jobs=-1)
        selector.fit(X, y)
        return X.columns[selector.support_].tolist()

    def _run_boruta(self, X, y, **kwargs):
        if BorutaPy is None:
            print("   [!] Boruta no instalado. Saltando.")
            return []
        print("   -> Ejecutando Boruta (Shadow Features)...")
        rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', max_depth=5, n_jobs=-1)
        # Boruta requiere arrays numpy
        feat_selector = BorutaPy(rf, n_estimators='auto', verbose=0, random_state=42, max_iter=50)
        feat_selector.fit(X.values, y.values)
        return X.columns[feat_selector.support_].tolist()

    def _run_genetic(self, X, y, **kwargs):
        if GeneticSelectionCV is None:
            print("   [!] Sklearn-genetic no instalado. Saltando.")
            return []
        print("   -> Ejecutando Algoritmo Genético...")
        est = LogisticRegression(solver='liblinear', class_weight='balanced')
        selector = GeneticSelectionCV(est, cv=3, verbose=0, scoring="balanced_accuracy", max_features=30,
                                      n_population=30, crossover_proba=0.5, mutation_proba=0.2,
                                      n_generations=10, crossover_independent_proba=0.5,
                                      mutation_independent_proba=0.05, tournament_size=3,
                                      n_gen_no_change=3, caching=True, n_jobs=-1)
        selector.fit(X, y)
        return X.columns[selector.support_].tolist()

    def _run_kbest_mi(self, X, y, **kwargs):
        print("   -> Ejecutando SelectKBest (Mutual Information)...")
        # Captura relaciones no lineales
        selector = SelectKBest(mutual_info_classif, k=25)
        selector.fit(X, y)
        return X.columns[selector.get_support()].tolist()

    def _run_tree_importance(self, X, y, **kwargs):
        print("   -> Ejecutando Tree Importance (XGBoost/RF style)...")
        model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        model.fit(X, y)
        # Seleccionar features con importancia > media
        selector = SelectFromModel(model, threshold='mean', prefit=True)
        return X.columns[selector.get_support()].tolist()

    # =========================================================================
    # 3. EVALUADOR DE DESEMPEÑO (Judge)
    # =========================================================================
    def evaluate_subset(self, features, X_train, y_train, X_test, y_test, groups_train, is_multiclass=False):
        """
        Entrena un modelo estandarizado (Logistic Regression) sobre el subset de features
        para calcular métricas comparables (AIC, Accuracy, etc.).
        """
        if not features:
            return None

        # Filtramos datasets
        X_tr_sub = X_train[features]
        X_te_sub = X_test[features]

        # Modelo Juez: Regresión Logística (Permite calcular AIC y es robusta)
        # Para Multiclase usamos 'multinomial', para Binario 'ovr'
        multi_mode = 'multinomial' if is_multiclass else 'ovr'
        solver = 'lbfgs' # Bueno para multiclass
        
        model = LogisticRegression(solver=solver, multi_class=multi_mode, 
                                   max_iter=2000, class_weight='balanced')
        model.fit(X_tr_sub, y_train)
        
        # Predicciones
        y_pred = model.predict(X_te_sub)
        y_prob = model.predict_proba(X_te_sub)

        # --- Métricas ---
        metrics = {}
        metrics['n_features'] = len(features)
        metrics['accuracy'] = accuracy_score(y_test, y_pred)
        metrics['mcc'] = matthews_corrcoef(y_test, y_pred)
        metrics['log_loss'] = log_loss(y_test, y_prob)

        # AIC (Akaike Information Criterion)
        # AIC = 2k - 2ln(L).  k = n_features + intercept
        # Usamos log_loss para estimar likelihood: L ~ exp(-log_loss * N)
        # ln(L) ~ -log_loss * N
        N = len(y_test)
        k = len(features) + (1 if not is_multiclass else len(np.unique(y_test))) 
        ll = -metrics['log_loss'] * N 
        metrics['aic'] = 2*k - 2*ll

        if is_multiclass:
            # Multiclase Metrics
            metrics['f1_weighted'] = f1_score(y_test, y_pred, average='weighted')
            # AUPRC para multiclase (One-vs-Rest macro)
            # Esto es complejo, usamos aproximación macro
            metrics['auprc'] = average_precision_score(pd.get_dummies(y_test), y_prob, average="macro")
        else:
            # Binario Metrics
            metrics['f1'] = f1_score(y_test, y_pred)
            metrics['auprc'] = average_precision_score(y_test, y_prob[:, 1])
            metrics['roc_auc'] = roc_auc_score(y_test, y_prob[:, 1])
        
        return metrics

    # =========================================================================
    # 4. ORQUESTADOR (Run Competition)
    # =========================================================================
    def run_competition(self, df, target_col, group_col, is_multiclass=False):
        """
        Ejecuta todos los selectores, evalúa y guarda resultados.
        """
        # 1. Preparar Datos
        X_train, X_test, y_train, y_test, groups_train = self.prepare_data(df, target_col, group_col)

        # Mapa de Selectores
        selectors_map = {
            "Lasso (L1)": self._run_lasso,
            "RFECV (Random Forest)": self._run_rfecv,
            "SelectKBest (Mutual Info)": self._run_kbest_mi,
            "Tree Importance (Mean)": self._run_tree_importance,
            "SFS (Forward)": self._run_sfs,
            "Boruta": self._run_boruta,
            # "Genetic": self._run_genetic # Descomentar si se instala
        }

        print(f"\n[COMPETENCIA] Iniciando evaluación de {len(selectors_map)} métodos...")
        
        for name, func in selectors_map.items():
            print(f"\n--- Método: {name} ---")
            try:
                # A. Selección
                selected_feats = func(X_train, y_train)
                print(f"   -> Seleccionó {len(selected_feats)} features.")
                
                # B. Evaluación
                if len(selected_feats) == 0:
                    print("   [!] No seleccionó nada. Saltando evaluación.")
                    continue
                    
                metrics = self.evaluate_subset(selected_feats, X_train, y_train, X_test, y_test, groups_train, is_multiclass)
                
                # C. Guardar Resultados
                self.results[name] = {
                    "features": selected_feats,
                    "metrics": metrics
                }
                
            except Exception as e:
                print(f"   [ERROR] Falló el método {name}: {str(e)}")

        # 5. Guardar JSON Final
        self._save_results_json(target_col)
        return pd.DataFrame.from_dict({k: v['metrics'] for k, v in self.results.items()}, orient='index')

    def _save_results_json(self, target_name):
        """
        Genera el JSON enriquecido con metadatos del diccionario.
        """
        final_output = {}
        
        for model_name, data in self.results.items():
            feats = data['features']
            
            # Enriquecer con Categoría/Subcategoría
            feat_details = []
            for f in feats:
                info = {'name': f}
                if f in self.meta_dict.index:
                    row = self.meta_dict.loc[f]
                    # Manejo de si devuelve Series (duplicados) o valor
                    if isinstance(row, pd.DataFrame): row = row.iloc[0]
                    info['category'] = str(row['category'])
                    info['subcategory'] = str(row['subcategory'])
                feat_details.append(info)
                
            final_output[model_name] = {
                'metrics': data['metrics'],
                'feature_count': len(feats),
                'selected_features_details': feat_details
            }
            
        filename = f"results_selectors_{target_name}_{datetime.now().strftime('%Y%m%d')}.json"
        
        # Convertir tipos de numpy a nativos para JSON serialization
        def convert(o):
            if isinstance(o, np.int64): return int(o)
            if isinstance(o, np.float32): return float(o)
            return o

        with open(filename, 'w') as f:
            json.dump(final_output, f, default=convert, indent=4)
        print(f"\n[OUTPUT] Resultados detallados guardados en: {filename}")

    # =========================================================================
    # 5. VISUALIZACIÓN
    # =========================================================================
    def visualize_comparison(self):
        """Genera gráficos comparativos de los modelos."""
        if not self.results:
            print("No hay resultados para visualizar.")
            return

        metrics_df = pd.DataFrame.from_dict({k: v['metrics'] for k, v in self.results.items()}, orient='index')
        metrics_df = metrics_df.sort_values('mcc', ascending=False) # Ordenar por MCC (bueno para desbalance)

        # Plot 1: Métricas Principales
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        sns.barplot(x=metrics_df.index, y='mcc', data=metrics_df, ax=axes[0], palette='viridis')
        axes[0].set_title("Matthews Correlation Coef (MCC)")
        axes[0].tick_params(axis='x', rotation=45)
        
        if 'auprc' in metrics_df.columns:
            sns.barplot(x=metrics_df.index, y='auprc', data=metrics_df, ax=axes[1], palette='magma')
            axes[1].set_title("AUPRC (Precision-Recall)")
            axes[1].tick_params(axis='x', rotation=45)
        
        # Plot AIC vs Complexity
        sns.scatterplot(data=metrics_df, x='n_features', y='aic', hue=metrics_df.index, s=200, ax=axes[2])
        axes[2].set_title("Eficiencia: AIC vs # Features")
        axes[2].set_ylabel("AIC (Menor es mejor)")
        axes[2].set_xlabel("Cantidad de Features")
        
        plt.tight_layout()
        plt.show()

        # Plot 2: Intersección de Features (Frecuencia)
        # Contar qué features fueron seleccionadas por más modelos
        all_feats = []
        for res in self.results.values():
            all_feats.extend(res['features'])
            
        feat_counts = pd.Series(all_feats).value_counts().head(20)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(x=feat_counts.values, y=feat_counts.index, palette='coolwarm')
        plt.title("Top 20 Features más votadas por los Selectores")
        plt.xlabel("Cantidad de Modelos que la eligieron")
        plt.show()