# =========================================================================
# LIBRERÍAS IMPORTADAS
# =========================================================================

# Básicas para manejo de datos
import pandas as pd
import numpy as np
import json
import os
import glob
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import joblib
from joblib import Parallel, delayed
from collections import Counter

# Modelos y Selectores
from sklearn.feature_selection import (RFECV, SequentialFeatureSelector, SelectKBest, f_classif, mutual_info_classif, SelectFromModel)
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, log_loss, average_precision_score, roc_auc_score, confusion_matrix, precision_recall_curve)
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
from xgboost import XGBClassifier

# Imports opcionales con manejo de errores
try:
    from boruta import BorutaPy
except ImportError:
    BorutaPy = None

try:
    from sklearn_genetic import GAFeatureSelectionCV
except ImportError:
    GAFeatureSelectionCV = None

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from sklearn.svm import SVC, LinearSVC
from sklearn.inspection import permutation_importance

# =========================================================================
# CLASE PRINCIPAL DEL PIPELINE DE SELECTORES
# =========================================================================
class DepressionFeaturePipeline:
    """
    Pipeline automatizado para selección de features mediante competencia de múltiples algoritmos.
    Diseñado para predicción de riesgo de depresión con validación grupal (sin data leakage).
    
    DESCRIPCIÓN GENERAL:
    Ejecuta 13 métodos de selección de features (filtros, wrappers, embedded, metaheurísticos),
    evalúa cada subset con un doble juez (LogisticRegression + RandomForest), y genera reportes
    comparativos con métricas (MCC, AUPRC, AIC) y metadatos de features.
    
    MÉTODOS DE SELECCIÓN DISPONIBLES:
    - Filtros: Correlation (Pearson/Spearman), SelectKBest (Mutual Info)
    - Tree-based: RandomForest, LightGBM
    - Lineales: Lasso (L1), ElasticNet (L1+L2), SVM Linear
    - Wrappers: RFECV (Recursive), SFS (Forward), Boruta (Shadow)
    - Metaheurísticos: Genetic Algorithm (CatBoost)
    - Kernel: SVM Radial (Permutation)
    
    FLUJO DE TRABAJO:
    1. Preparación: Split train/test con GroupShuffleSplit (mantiene integridad de participantes)
    2. Selección: Cada método elige su subset óptimo (con CV grupal interno si aplica)
    3. Evaluación: Doble juez entrena modelos con el subset y calcula métricas en test
    4. Reporte: Exporta JSON detallado + CSVs (matriz de selección + features por método)
    
    EJEMPLO BÁSICO:
    >>> pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_01")
    >>> results = pipeline.run_competition(df, target_col='binary_risk', group_col='id_participant')
    >>> print(results.sort_values('linear_mcc', ascending=False))  # Ordenar por MCC
    
    EJEMPLO AVANZADO (Paralelo + Selectores Rápidos):
    >>> pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_fast", verbose=False)
    >>> results = pipeline.run_competition(df, target_col='binary_risk', group_col='id_participant',
    ...                                     n_jobs=-1, selectors='fast')
    
    OUTPUTS GENERADOS:
    - features/{experiment_name}/logs/pipeline_YYYYMMDD_HHMMSS.log (log detallado)
    - features/{experiment_name}/results_selectors_{target}_{experiment}_YYYYMMDD_HHMMSS.json
    - features/{experiment_name}/f_summary_{target}_{experiment}_YYYYMMDD_HHMMSS.csv (matriz)
    - features/{experiment_name}/features_{method}_{target}_{experiment}_YYYYMMDD_HHMMSS.csv (individuales)
    
    NOTAS TÉCNICAS:
    - Validación grupal evita data leakage (mismo participante no en train y test)
    - Escalado interno por selector (evita leakage en CV)
    - Manejo robusto de NaN, clases desbalanceadas y grupos pequeños
    - Progress bar automática (tqdm) en modo secuencial
    - Paralelización con joblib (backend='loky')
    """
    
    def __init__(self, dictionary_df, experiment_name="depression_risk_v1", config=None, verbose=True):
        """
        Inicializa el pipeline de competencia de selectores.
        :param dictionary_df: DataFrame del diccionario de características (para enriquecer el reporte).
        :param experiment_name: Nombre del experimento para organizar resultados.
        :param config: Diccionario de configuración personalizada. Si None, usa valores por defecto.
        :param verbose: Si True, muestra logs INFO. Si False, solo WARNING/ERROR.
        """
        self.meta_dict = dictionary_df.set_index('feature_name')
        self.experiment_name = experiment_name
        self.results = {}
        self.scaler = None
        self.best_model_info = None
        self.verbose = verbose
        
        # Configurar sistema de logging estructurado
        self._setup_logging()
        
        # Configuración de parámetros (con valores por defecto)
        default_config = {
            # --- Cross-Validation ---
            'cv_n_splits': 3,
            
            # --- Lasso ---
            'lasso_C': 0.1,
            
            # --- RFECV ---
            'rfecv_n_estimators': 50,
            'rfecv_max_depth': 5,
            'rfecv_step': 0.05,
            'rfecv_min_features': 5,
            
            # --- SFS ---
            'sfs_tol': 0.001,
            'sfs_max_iter': 1000,
            
            # --- Boruta ---
            'boruta_n_estimators': 100,
            'boruta_max_depth': 5,
            'boruta_max_iter': 50,
            
            # --- Genetic Algorithm ---
            'genetic_population_size': 30,
            'genetic_crossover_prob': 0.5,
            'genetic_mutation_prob': 0.2,
            'genetic_generations': 10,
            'genetic_tournament_size': 3,
            'genetic_catboost_iterations': 50,
            'genetic_catboost_depth': 5,
            'genetic_catboost_learning_rate': 0.1,
            'genetic_catboost_l2_leaf_reg': 3.0,
            
            # --- SelectKBest ---
            'kbest_k_max': 25,
            'kbest_k_min': 5,
            'kbest_k_ratio': 0.3,
            
            # --- Tree Importance ---
            'tree_n_estimators': 100,
            'tree_percentile': 75,
            'tree_min_features': 10,
            
            # --- LightGBM ---
            'lightgbm_n_estimators': 100,
            'lightgbm_max_depth': 5,
            'lightgbm_learning_rate': 0.1,
            'lightgbm_num_leaves': 31,
            'lightgbm_min_child_samples': 20,
            'lightgbm_reg_alpha': 0.0,
            'lightgbm_reg_lambda': 0.0,
            'lightgbm_percentile': 75,
            'lightgbm_min_features': 10,
            
            # --- Correlation Filter ---
            'correlation_threshold': 0.6,
            
            # --- SVM Linear ---
            'svm_linear_C': 0.01,
            'svm_linear_max_iter': 2000,
            
            # --- SVM RBF ---
            'svm_rbf_n_repeats': 5,
            
            # --- ElasticNet ---
            'elasticnet_l1_ratio': 0.5,
            'elasticnet_C': 0.1,
            'elasticnet_max_iter': 2000,
            
            # --- Evaluador (Judge) ---
            'judge_logreg_max_iter': 3000,
            'judge_rf_n_estimators': 200,
            'judge_rf_max_depth': 12
        }
        
        # Merge de configuración personalizada con defaults
        self.config = default_config.copy()
        if config is not None:
            self.config.update(config)
        
        # Grupos predefinidos de selectores (clasificados por velocidad/complejidad)
        self.selector_groups = {
            'fast': ['Correlation Filter (Pearson)', 'Correlation Filter (Spearman)', 'SelectKBest (f_classif)', 'Tree Importance (RandomForest)'],
            'medium': ['Lasso (L1)', 'SVM Linear (L1)', 'ElasticNet (L1+L2)', 'SVM RBF (Permutation)', 'LightGBM Importance'],
            'slow': ['RFECV (RandomForest)', 'SFS (LogisticRegression)', 'Boruta', 'Genetic Algorithm'],
            'all': None  # None significa todos los selectores disponibles
        }
    
    def _setup_logging(self):
        """
        Configura el sistema de logging con formato timestamp y archivo .log
        """
        # Crear logger único para esta instancia
        self.logger = logging.getLogger(f"DepressionPipeline.{self.experiment_name}")
        self.logger.setLevel(logging.DEBUG)  # Captura todo, filtramos por handler
        
        # Limpiar handlers previos para evitar duplicados
        if self.logger.handlers:
            self.logger.handlers.clear()
        
        # Formato con timestamp completo
        formatter = logging.Formatter(
            '%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Handler 1: Console (respeta verbose)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO if self.verbose else logging.WARNING)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # Handler 2: Archivo (siempre guarda todo en DEBUG)
        log_dir = os.path.join('features', self.experiment_name, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f'pipeline_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        self.logger.info(f"Logging inicializado: {log_file}")
        self.logger.info(f"Experimento: {self.experiment_name}")
        
        # Evitar propagación al logger raíz
        self.logger.propagate = False
    
    def setup_logging(self, level=logging.INFO, log_file=None):
        """
        Permite reconfigurar el logging después de inicialización.
        :param level: Nivel de logging (logging.DEBUG, INFO, WARNING, ERROR)
        :param log_file: Ruta personalizada para archivo de log (opcional)
        """
        # Actualizar nivel del console handler
        for handler in self.logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                handler.setLevel(level)
        
        # Si se especifica log_file personalizado, agregar handler adicional
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            custom_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
            custom_handler.setLevel(logging.DEBUG)
            formatter = logging.Formatter(
                '%(asctime)s [%(levelname)s] %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            custom_handler.setFormatter(formatter)
            self.logger.addHandler(custom_handler)
            self.logger.info(f"Log adicional configurado: {log_file}")
    
    def get_config(self):
        """
        Retorna la configuración actual del pipeline.
        Útil para debugging y documentación de experimentos.
        """
        return self.config.copy()
    
    def update_config(self, new_config):
        """
        Actualiza parámetros de configuración después de inicialización.
        :param new_config: Diccionario con parámetros a actualizar.
        """
        self.config.update(new_config)
        self.logger.info(f"Configuración actualizada: {list(new_config.keys())}")
    
    def setup_logging(self, level=logging.INFO, log_file=None):
        """
        Configura el nivel de logging y opcionalmente guarda logs en archivo.
        
        :param level: Nivel de logging (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR)
        :param log_file: Ruta del archivo donde guardar logs. Si None, solo consola.
        
        Ejemplo:
            pipeline.setup_logging(level=logging.DEBUG, log_file="features/logs/experiment.log")
        """
        self.logger.setLevel(level)
        
        # Limpiar handlers existentes
        self.logger.handlers.clear()
        
        # Handler de consola
        console_handler = logging.StreamHandler()
        console_formatter = logging.Formatter('[%(levelname)s] %(message)s')
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # Handler de archivo (opcional)
        if log_file is not None:
            # Crear directorio si no existe
            log_dir = os.path.dirname(log_file)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file, mode='a')
            file_formatter = logging.Formatter(
                '%(asctime)s - [%(levelname)s] - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
            
            self.logger.info(f"Logging configurado: Nivel={logging.getLevelName(level)}, Archivo={log_file}")
    
    def _get_group_cv(self, n_splits=None):
        """
        Helper que retorna un CV estratificado por grupos con fallback a GroupKFold.
        Evita errores cuando hay pocos grupos o clases desbalanceadas.
        """
        if n_splits is None:
            n_splits = self.config['cv_n_splits']
            
        try:
            # Intentar con estratificación (ideal)
            return StratifiedGroupKFold(n_splits=n_splits)
        except Exception:
            # Fallback a CV por grupos sin estratificación
            self.logger.warning("StratifiedGroupKFold no disponible, usando GroupKFold")
            return GroupKFold(n_splits=n_splits)

    def get_available_selectors(self, group=None):
        """
        Devuelve la lista de selectores disponibles.
        
        :param group: Si se especifica, devuelve solo los selectores del grupo ('fast', 'medium', 'slow').
                      Si es None, devuelve TODOS los selectores.
        :return: Lista de nombres de selectores disponibles.
        
        EJEMPLOS:
        >>> pipeline.get_available_selectors('fast')
        ['Correlation Filter', 'SelectKBest (f_classif)', 'Tree Importance (RandomForest)']
        
        >>> pipeline.get_available_selectors()
        ['Correlation Filter (>0.85)', 'SelectKBest (Mutual Info)', ...]  # Todos
        """
        # Mapa completo de selectores disponibles (nombres reales del sistema)
        all_selectors = [
            "Correlation Filter Pearson",
            "Correlation Filter Spearman",
            "SelectKBest (Mutual Info)",
            "Tree Importance (Mean)",
            "LightGBM Importance",
            "Lasso (L1)",
            "ElasticNet (L1+L2)",
            "SVM Linear (L1)",
            "RFECV (Random Forest)",
            "Boruta",
            "SVM Radial (Permutation)",
            "SFS (Forward)",
            "Genetic (CatBoost)"
        ]
        
        if group is None:
            return all_selectors
        
        if group not in self.selector_groups:
            self.logger.error(f"Grupo '{group}' no existe. Opciones: {list(self.selector_groups.keys())}")
            return []
        
        # Mapeo de nombres simplificados a nombres reales
        name_mapping = {
            'Correlation Filter (Pearson)': 'Correlation Filter Pearson',
            'Correlation Filter (Spearman)': 'Correlation Filter Spearman',
            'SelectKBest (f_classif)': 'SelectKBest (Mutual Info)',
            'Tree Importance (RandomForest)': 'Tree Importance (Mean)',
            'LightGBM Importance': 'LightGBM Importance',
            'Lasso (L1)': 'Lasso (L1)',
            'SVM Linear (L1)': 'SVM Linear (L1)',
            'ElasticNet (L1+L2)': 'ElasticNet (L1+L2)',
            'SVM RBF (Permutation)': 'SVM Radial (Permutation)',
            'RFECV (RandomForest)': 'RFECV (Random Forest)',
            'SFS (LogisticRegression)': 'SFS (Forward)',
            'Boruta': 'Boruta',
            'Genetic Algorithm': 'Genetic (CatBoost)',
            'Genetic': 'Genetic (CatBoost)'
        }
        
        # Obtener selectores del grupo
        group_selectors = self.selector_groups.get(group, [])
        if group_selectors is None:  # 'all' devuelve None
            return all_selectors
        
        # Convertir nombres simplificados a nombres reales
        return [name_mapping.get(s, s) for s in group_selectors]
    
    def _filter_selectors(self, selectors_map, selectors='all', exclude_selectors=None):
        """
        Filtra el mapa de selectores según los parámetros especificados.
        
        :param selectors_map: Diccionario completo {nombre: función}
        :param selectors: 'all', grupo ('fast', 'medium', 'slow'), o lista de nombres
        :param exclude_selectors: Lista de selectores a excluir (opcional)
        :return: Diccionario filtrado {nombre: función}
        """
        # PASO 1: Determinar selectores a incluir
        if isinstance(selectors, str):
            # Opción grupo predefinido
            if selectors == 'all':
                selected_names = list(selectors_map.keys())
            elif selectors in self.selector_groups:
                selected_names = self.get_available_selectors(selectors)
            else:
                self.logger.error(f"Grupo '{selectors}' no válido. Usando 'all'.")
                selected_names = list(selectors_map.keys())
        elif isinstance(selectors, list):
            # Opción lista personalizada
            selected_names = selectors
        else:
            self.logger.error(f"Tipo de 'selectors' no válido: {type(selectors)}. Usando 'all'.")
            selected_names = list(selectors_map.keys())
        
        # PASO 2: Aplicar exclusiones
        if exclude_selectors:
            # Crear mapeo de nombres simplificados a nombres reales
            name_mapping = {
                'Correlation Filter (Pearson)': 'Correlation Filter Pearson',
                'Correlation Filter (Spearman)': 'Correlation Filter Spearman',
                'SelectKBest (f_classif)': 'SelectKBest (Mutual Info)',
                'Tree Importance (RandomForest)': 'Tree Importance (Mean)',
                'LightGBM Importance': 'LightGBM Importance',
                'Lasso (L1)': 'Lasso (L1)',
                'SVM Linear (L1)': 'SVM Linear (L1)',
                'ElasticNet (L1+L2)': 'ElasticNet (L1+L2)',
                'SVM RBF (Permutation)': 'SVM Radial (Permutation)',
                'RFECV (RandomForest)': 'RFECV (Random Forest)',
                'SFS (LogisticRegression)': 'SFS (Forward)',
                'Boruta': 'Boruta',
                'Genetic Algorithm': 'Genetic (CatBoost)',
                'Genetic': 'Genetic (CatBoost)'
            }
            
            # Normalizar nombres de exclusión
            normalized_excludes = []
            for ex in exclude_selectors:
                normalized_excludes.append(name_mapping.get(ex, ex))
            
            selected_names = [s for s in selected_names if s not in normalized_excludes]
        
        # PASO 3: Filtrar selectors_map
        filtered_map = {}
        for name in selected_names:
            if name in selectors_map:
                filtered_map[name] = selectors_map[name]
            else:
                # Buscar coincidencias parciales (ej. "Lasso" vs "Lasso (L1)")
                matches = [k for k in selectors_map.keys() if name.lower() in k.lower()]
                if matches:
                    # Si hay múltiples coincidencias, tomamos la primera
                    match_key = matches[0]
                    filtered_map[match_key] = selectors_map[match_key]
                    if len(matches) > 1:
                        self.logger.warning(f"Múltiples coincidencias para '{name}': {matches}. Usando '{match_key}'")
                else:
                    self.logger.warning(f"Selector '{name}' no encontrado en selectors_map. Ignorando.")
        
        return filtered_map

    # =========================================================================
    # 1. PREPARACIÓN DE DATOS (Group Split & Scaling)
    # =========================================================================
    def prepare_data(self, df, target_col, group_col, test_size=0.2, random_state=42):
        """
        Divide los datos respetando la integridad del participante.
        Asume que el dataset ya está limpio.
        
        :param df: DataFrame limpio con features y target
        :param target_col: Nombre de la columna objetivo
        :param group_col: Nombre de la columna de agrupación (participantes)
        :param test_size: Proporción del test set (default: 0.2)
        :param random_state: Semilla para reproducibilidad
        :return: X_train, X_test, y_train, y_test, groups_train
        """
        self.logger.info(f"Iniciando preparación para target: '{target_col}'")
        
        # Filtrar columnas numéricas (excluir solo group_col y target_col)
        cols_exclude = [group_col, target_col]
        
        # Selección de features numéricas
        features = [c for c in df.columns if c not in cols_exclude and np.issubdtype(df[c].dtype, np.number)]
        
        self.logger.info(f"Features numéricas seleccionadas: {len(features)}")
        
        X = df[features]
        y = df[target_col]
        groups = df[group_col]
        
        # Verificación de nulos (solo advertir si existen)
        null_counts = X.isnull().sum()
        total_nulls = null_counts.sum()
        
        if total_nulls > 0:
            self.logger.warning(f"⚠️ {total_nulls} valores NaN encontrados en {(null_counts > 0).sum()} features")
            self.logger.warning(f"Features con NaN: {null_counts[null_counts > 0].to_dict()}")
            self.logger.warning("El dataset debería estar limpio. Considera revisar el preprocesamiento.")
        
        # Validar distribución de clases
        class_counts = y.value_counts()
        min_class_count = class_counts.min()
        self.logger.info(f"Distribución de clases: {class_counts.to_dict()}")
        
        if min_class_count < 10:
            self.logger.warning(
                f"Clase minoritaria tiene solo {min_class_count} muestras. "
                f"Esto puede causar problemas en CV estratificado."
            )
        
        # Validar número de grupos únicos
        n_unique_groups = groups.nunique()
        self.logger.info(f"Participantes únicos totales: {n_unique_groups}")
        
        if n_unique_groups < 10:
            self.logger.warning(f"Solo {n_unique_groups} participantes disponibles. CV grupal puede ser inestable.")

        # Group Split
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X, y, groups))

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        groups_train = groups.iloc[train_idx].reset_index(drop=True)
        groups_test = groups.iloc[test_idx].reset_index(drop=True)
        
        # Logs detallados del split
        self.logger.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
        self.logger.info(f"Participantes en train: {groups_train.nunique()}, Participantes en test: {groups_test.nunique()}")
        
        # Cada selector manejará su propio escalado según necesite 
        self.logger.debug("Datos sin escalar (cada selector manejará su escalado)")
        
        return X_train, X_test, y_train, y_test, groups_train

    # =========================================================================
    # 2. DEFINICIÓN DE SELECTORES (Engine)
    # =========================================================================
    
    def _run_lasso(self, X, y, **kwargs):
        # Lasso penaliza coeficientes a cero. Ideal para selección rala.
        # Usamos LogisticRegression con penalidad L1 (Lasso)
        self.logger.debug("Ejecutando Lasso (L1)...")
        # Escalamos internamente (no hay CV, así que no hay leakage)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LogisticRegression(
            penalty='l1', 
            solver='liblinear', 
            C=self.config['lasso_C'], 
            class_weight='balanced', 
            random_state=42
        )
        model.fit(X_scaled, y)
        selector = SelectFromModel(model, prefit=True)
        return X.columns[selector.get_support()].tolist()

    def _run_rfecv(self, X, y, groups=None, **kwargs):
        self.logger.debug("Ejecutando RFECV (Recursivo con Grupos)...")
        # CV grupal con fallback
        cv_inner = self._get_group_cv()
        
        # Pipeline para escalar dentro de cada fold del CV
        est = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(
                n_estimators=self.config['rfecv_n_estimators'], 
                max_depth=self.config['rfecv_max_depth'], 
                class_weight='balanced', 
                n_jobs=-1, 
                random_state=42
            ))
        ])
        
        # importance_getter para acceder al RandomForest dentro del Pipeline
        selector = RFECV(
            estimator=est, 
            step=self.config['rfecv_step'], 
            cv=cv_inner, 
            scoring='balanced_accuracy', 
            min_features_to_select=self.config['rfecv_min_features'], 
            n_jobs=-1,
            importance_getter='named_steps.clf.feature_importances_'  # Acceso correcto al RF
        )
        
        # Pasamos los grupos al fit del selector
        selector.fit(X, y, groups=groups)
        return X.columns[selector.support_].tolist()

    def _run_sfs(self, X, y, groups=None, **kwargs):
        from sklearn import set_config
        
        self.logger.debug("Ejecutando SFS (Sequential Forward Selection con Grupos)...")
        # Habilitar metadata routing para pasar groups
        set_config(enable_metadata_routing=True)
        
        # Pipeline para manejar escalado en CV interno
        est = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(
                solver='liblinear', 
                class_weight='balanced', 
                max_iter=self.config['sfs_max_iter']
            ))
        ])
        
        # CV grupal si hay grupos disponibles
        if groups is not None:
            cv = self._get_group_cv()
        else:
            cv = self.config['cv_n_splits']  # CV estratificado estándar
        
        # 'auto': Selecciona features hasta que la mejora sea < tol
        selector = SequentialFeatureSelector(
            est, 
            n_features_to_select='auto',  # Selección automática basada en performance
            tol=self.config['sfs_tol'],  # Tolerancia de mejora
            direction='forward', 
            scoring='balanced_accuracy', 
            cv=cv,  # CV grupal o estándar
            n_jobs=-1
        )
        
        # Pasar grupos al fit si están disponibles
        if groups is not None:
            selector.fit(X, y, groups=groups)
        else:
            selector.fit(X, y)
        
        # Restaurar configuración por defecto
        set_config(enable_metadata_routing=False)
        
        return X.columns[selector.support_].tolist()

    def _run_boruta(self, X, y, groups=None, **kwargs):
        """
        Boruta Shadow Features.
        NOTA: La biblioteca BorutaPy no soporta grupos nativamente.
        Escala y ejecuta sobre todo el dataset de entrenamiento.
        """
        if BorutaPy is None:
            self.logger.warning("Boruta no instalado. Saltando.")
            return []
        self.logger.debug("Ejecutando Boruta (Shadow Features)...")
        if groups is not None:
            self.logger.warning("Boruta no soporta grupos, ejecutando sin validación grupal")
        
        # Escalamos internamente
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        rf = RandomForestClassifier(
            n_estimators=self.config['boruta_n_estimators'], 
            class_weight='balanced', 
            max_depth=self.config['boruta_max_depth'], 
            n_jobs=-1, 
            random_state=42
        )
        # Boruta requiere arrays numpy
        feat_selector = BorutaPy(
            rf, 
            n_estimators='auto', 
            verbose=0, 
            random_state=42, 
            max_iter=self.config['boruta_max_iter']
        )
        feat_selector.fit(X_scaled, y.values)
        return X.columns[feat_selector.support_].tolist()

    def _run_genetic(self, X, y, groups=None, **kwargs):
        """
        Algoritmo Genético con CatBoost como evaluador.
        Usa GAFeatureSelectionCV de sklearn-genetic-opt.
        
        CatBoost ofrece:
        - Importancias más estables que RandomForest
        - Mejor manejo de desbalance con auto_class_weights
        - Ordered boosting para reducir overfitting
        
        LIMITACIÓN: sklearn-genetic-opt NO soporta validación grupal directamente.
        GAFeatureSelectionCV.fit() no acepta el parámetro 'groups', por lo que 
        usamos CV estratificado estándar en lugar de grupal.
        """
        if GAFeatureSelectionCV is None:
            self.logger.warning("Sklearn-genetic no instalado. Saltando.")
            return []
        
        try:
            from catboost import CatBoostClassifier
        except ImportError:
            self.logger.warning("CatBoost no instalado. Ejecuta: pip install catboost")
            self.logger.info("Usando RandomForest como fallback...")
            # Fallback a RandomForest si CatBoost no está disponible
            from sklearn.ensemble import RandomForestClassifier
            clf = RandomForestClassifier(
                n_estimators=50,
                max_depth=5,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
            use_catboost = False
        else:
            # Calcular scale_pos_weight para desbalance
            n_negative = len(y[y == 0])
            n_positive = len(y[y == 1]) if len(y[y == 1]) > 0 else 1
            scale_pos_weight = n_negative / n_positive
            
            clf = CatBoostClassifier(
                iterations=self.config['genetic_catboost_iterations'],
                depth=self.config['genetic_catboost_depth'],
                learning_rate=self.config['genetic_catboost_learning_rate'],
                l2_leaf_reg=self.config['genetic_catboost_l2_leaf_reg'],
                auto_class_weights='Balanced',  # Manejo automático de desbalance
                random_state=42,
                verbose=False,  # Silenciar output
                thread_count=-1  # Usar todos los cores
            )
            use_catboost = True

        self.logger.debug(f"Ejecutando Algoritmo Genético (evaluador: {'CatBoost' if use_catboost else 'RandomForest'})...")
        if groups is not None:
            self.logger.warning("Algoritmo Genético no soporta validación grupal (limitación de sklearn-genetic-opt), usando CV estratificado")
        
        # Pipeline para escalar dentro de cada fold
        # NOTA: CatBoost no requiere escalado, pero lo incluimos por consistencia con pipeline
        est = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', clf)
        ])
        
        # Parámetros optimizados para balance tiempo/calidad
        # Usar CV estratificado estándar (no grupal)
        selector = GAFeatureSelectionCV(
            estimator=est, 
            cv=self.config['cv_n_splits'],  # CV estratificado estándar (int)             
            scoring="balanced_accuracy",
            n_jobs=-1,
            verbose=0,
            population_size=self.config['genetic_population_size'],
            crossover_probability=self.config['genetic_crossover_prob'],
            mutation_probability=self.config['genetic_mutation_prob'],
            generations=self.config['genetic_generations'],
            tournament_size=self.config['genetic_tournament_size'],
            max_features=50
        )
        
        # GAFeatureSelectionCV NO acepta 'groups' en fit()
        selector.fit(X, y)
        
        return X.columns[selector.support_].tolist()

    def _run_kbest_mi(self, X, y, **kwargs):
        self.logger.debug("Ejecutando SelectKBest (Mutual Information)...")
        # Mutual Info no requiere escalado, pero lo hacemos por consistencia
        # k adaptativo: selecciona features según configuración
        k = min(
            self.config['kbest_k_max'], 
            max(self.config['kbest_k_min'], int(X.shape[1] * self.config['kbest_k_ratio']))
        )
        selector = SelectKBest(mutual_info_classif, k=k)
        selector.fit(X, y)
        return X.columns[selector.get_support()].tolist()

    def _run_tree_importance(self, X, y, **kwargs):
        self.logger.debug("Ejecutando Tree Importance (Random Forest)...")
        # Árboles no requieren escalado, pero podemos escalar por consistencia
        model = RandomForestClassifier(
            n_estimators=self.config['tree_n_estimators'], 
            class_weight='balanced', 
            random_state=42, 
            n_jobs=-1
        )
        model.fit(X, y)
        
        # Threshold adaptativo: usar percentil configurado
        # Más robusto que 'mean' que puede eliminar demasiadas features si la distribución es skewed
        importances = model.feature_importances_
        threshold_value = np.percentile(importances, self.config['tree_percentile'])
        
        selector = SelectFromModel(model, threshold=threshold_value, prefit=True)
        selected = X.columns[selector.get_support()].tolist()
        
        # Asegurar mínimo de features configurado
        if len(selected) < self.config['tree_min_features']:
            self.logger.debug(
                f"Solo {len(selected)} features con threshold percentil {self.config['tree_percentile']}, "
                f"usando top {self.config['tree_min_features']} por importancia"
            )
            top_indices = np.argsort(importances)[-self.config['tree_min_features']:]
            selected = X.columns[top_indices].tolist()
        
        return selected

    def _run_lightgbm_importance(self, X, y, **kwargs):
        """
        LightGBM Feature Importance.
        Gradient Boosting más rápido que RandomForest con importancias más precisas.
        No requiere escalado (tree-based), pero usa regularización para evitar overfitting.
        """
        try:
            import lightgbm as lgb
        except ImportError:
            self.logger.warning("LightGBM no instalado. Ejecuta: pip install lightgbm")
            return []
        
        self.logger.debug("Ejecutando LightGBM Importance...")
        
        # LightGBM no requiere escalado (tree-based), pero entrenamos directamente
        model = lgb.LGBMClassifier(
            n_estimators=self.config['lightgbm_n_estimators'],
            max_depth=self.config['lightgbm_max_depth'],
            learning_rate=self.config['lightgbm_learning_rate'],
            num_leaves=self.config['lightgbm_num_leaves'],
            min_child_samples=self.config['lightgbm_min_child_samples'],
            reg_alpha=self.config['lightgbm_reg_alpha'],      # L1 regularization
            reg_lambda=self.config['lightgbm_reg_lambda'],    # L2 regularization
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            verbose=-1  # Silenciar warnings internos
        )
        
        model.fit(X, y)
        
        # Threshold adaptativo: usar percentil configurado (similar a Tree Importance)
        importances = model.feature_importances_
        threshold_value = np.percentile(importances, self.config['lightgbm_percentile'])
        
        selector = SelectFromModel(model, threshold=threshold_value, prefit=True)
        selected = X.columns[selector.get_support()].tolist()
        
        # Asegurar mínimo de features configurado
        if len(selected) < self.config['lightgbm_min_features']:
            self.logger.debug(
                f"Solo {len(selected)} features con threshold percentil {self.config['lightgbm_percentile']}, "
                f"usando top {self.config['lightgbm_min_features']} por importancia"
            )
            top_indices = np.argsort(importances)[-self.config['lightgbm_min_features']:]
            selected = X.columns[top_indices].tolist()
        
        return selected

    def _run_correlation_pearson(self, X, y, threshold=None, **kwargs):
        """
        Filtro no supervisado (Correlación de Pearson).
        Elimina variables altamente correlacionadas entre sí (colinealidad lineal).
        De cada par correlacionado, elimina una arbitrariamente para reducir ruido.
        """
        # Threshold configurable vía kwargs o config
        if threshold is None:
            threshold = kwargs.get('threshold', self.config['correlation_threshold'])
        
        self.logger.debug(f"Ejecutando Filtro de Correlación Pearson (th={threshold})...")
        # Calcular matriz de correlación absoluta (Pearson por defecto)
        corr_matrix = X.corr(method='pearson').abs()
        
        # Seleccionar el triángulo superior de la matriz
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # Identificar columnas con correlación mayor al umbral
        to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
        
        # Retornar las columnas que SOBREVIVEN (Las que no están en to_drop)
        selected = [c for c in X.columns if c not in to_drop]
        return selected

    def _run_correlation_spearman(self, X, y, threshold=None, **kwargs):
        """
        Filtro no supervisado (Correlación de Spearman).
        Elimina variables altamente correlacionadas entre sí (colinealidad monotónica).
        Usa correlación de rangos, más robusta a outliers y relaciones no lineales.
        De cada par correlacionado, elimina una arbitrariamente para reducir ruido.
        """
        # Threshold configurable vía kwargs o config
        if threshold is None:
            threshold = kwargs.get('threshold', self.config['correlation_threshold'])
        
        self.logger.debug(f"Ejecutando Filtro de Correlación Spearman (th={threshold})...")
        # Calcular matriz de correlación absoluta (Spearman - basado en rangos)
        corr_matrix = X.corr(method='spearman').abs()
        
        # Seleccionar el triángulo superior de la matriz
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # Identificar columnas con correlación mayor al umbral
        to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
        
        # Retornar las columnas que SOBREVIVEN (Las que no están en to_drop)
        selected = [c for c in X.columns if c not in to_drop]
        return selected

    def _run_svm_linear(self, X, y, **kwargs):
        """
        SVM Lineal con penalización L1. 
        Similar a Lasso pero busca márgenes geométricos máximos en lugar de verosimilitud.
        """
        self.logger.debug("Ejecutando SVM Linear (L1 penalty)...")
        # Escalamos internamente (SVM requiere escalado)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        # dual=False es preferible cuando n_samples > n_features
        svm = LinearSVC(
            C=self.config['svm_linear_C'], 
            penalty="l1", 
            dual=False, 
            class_weight='balanced', 
            random_state=42, 
            max_iter=self.config['svm_linear_max_iter']
        )
        svm.fit(X_scaled, y)
        
        selector = SelectFromModel(svm, prefit=True)
        return X.columns[selector.get_support()].tolist()

    def _run_svm_rbf(self, X, y, **kwargs):
        """
        SVM Radial (No Lineal).
        El Kernel RBF no tiene coeficientes directos. Usamos 'Permutation Importance'
        para medir qué tanto cae el rendimiento si desordenamos una feature.
        """
        self.logger.debug("Ejecutando SVM Radial (Permutation Importance)...")
        # 1. Escalar y ajustar el modelo
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        svm_rbf = SVC(kernel='rbf', class_weight='balanced', random_state=42)
        svm_rbf.fit(X_scaled, y)
        
        # 2. Calcular importancia por permutación (puede tardar un poco)
        # n_repeats configurable para balance entre estabilidad y tiempo
        perm_importance = permutation_importance(
            svm_rbf, X_scaled, y, 
            n_repeats=self.config['svm_rbf_n_repeats'], 
            random_state=42, 
            n_jobs=-1
        )
        
        # 3. Selección: Nos quedamos con features cuya importancia media sea positiva
        # (Es decir, si las quitas, el modelo empeora).
        mask = perm_importance.importances_mean > 0
        return X.columns[mask].tolist()

    def _run_elasticnet(self, X, y, **kwargs):
        """
        Logistic Regression con ElasticNet.
        Es el punto medio entre Lasso (selección pura) y Ridge (manejo de colinealidad).
        l1_ratio configurable mezcla ambos mundos.
        """
        self.logger.debug("Ejecutando ElasticNet (LogReg L1+L2)...")
        # Escalamos internamente
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        # solver='saga' es necesario para elasticnet
        model = LogisticRegression(
            penalty='elasticnet', 
            solver='saga', 
            l1_ratio=self.config['elasticnet_l1_ratio'], 
            C=self.config['elasticnet_C'], 
            class_weight='balanced', 
            random_state=42, 
            max_iter=self.config['elasticnet_max_iter']
        )
        model.fit(X_scaled, y)
        selector = SelectFromModel(model, prefit=True)
        return X.columns[selector.get_support()].tolist()

    # =========================================================================
    # 3. EVALUADOR DE DESEMPEÑO (Judge)
    # =========================================================================
    def _calculate_judge_metrics(self, model, X_tr, y_tr, X_te, y_te, prefix, is_multiclass):
        """
        Función auxiliar para entrenar un juez y sacar métricas con un prefijo.
        Solo calcula MCC, AUPRC y AIC.
        
        AIC (Akaike Information Criterion):
        - Juez Lineal: AIC teórico estándar (k = n_features + intercept)
        - Juez RF: Pseudo-AIC heurístico (k = n_features para penalizar complejidad)
        """
        metrics = {}
        try:
            model.fit(X_tr, y_tr)
        except Exception as e:
            self.logger.warning(f"Juez {prefix} falló: {e}")
            return {}

        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)

        # Métrica 1: MCC (Matthews Correlation Coefficient)
        metrics[f'{prefix}_mcc'] = matthews_corrcoef(y_te, y_pred)
        
        # Métrica 2: AUPRC (Area Under Precision-Recall Curve)
        if is_multiclass:
            try:
                metrics[f'{prefix}_auprc'] = average_precision_score(pd.get_dummies(y_te), y_prob, average="macro")
            except:
                metrics[f'{prefix}_auprc'] = 0.0
        else:
            # Manejo seguro de probabilidades para binario
            if y_prob.shape[1] == 2:
                probs_pos = y_prob[:, 1]
            else:
                probs_pos = y_prob[:, 0]
                
            metrics[f'{prefix}_auprc'] = average_precision_score(y_te, probs_pos)
        
        # Métrica 3: AIC (Generalizado para ambos jueces)
        # Calcular log_loss (proxy de verosimilitud para ambos modelos)
        log_loss_value = log_loss(y_te, y_prob)
        
        N = len(y_te)
        ll = -log_loss_value * N  # Aproximación de Log-Likelihood
        
        if 'linear' in prefix:
            # AIC TEÓRICO: k = features + intercept
            # Binario: n_features + 1
            # Multiclase (multinomial): (n_features + 1) × (n_classes - 1)
            if is_multiclass:
                n_classes = len(np.unique(y_te))
                k = (X_tr.shape[1] + 1) * (n_classes - 1)
            else:
                k = X_tr.shape[1] + 1
        else:
            # PSEUDO-AIC para Random Forest (Heurístico)
            # k = número de features (penaliza complejidad del input)
            k = X_tr.shape[1]
        
        metrics[f'{prefix}_aic'] = 2*k - 2*ll
                
        return metrics

    def evaluate_subset(self, features, X_train, y_train, X_test, y_test, groups_train, is_multiclass=False):
        """
        DOBLE JUEZ: Evalúa el subset usando:
        1. Regresión Logística (Juez Lineal - Eficiencia y AIC)
        2. Random Forest (Juez No Lineal - Interacciones complejas)
        
        NOTA: Aquí SÍ escalamos porque es un split único train-test ya definido.
        No hay data leakage porque no estamos haciendo CV adicional.
        """
        if not features:
            return None

        # Slicing de features
        X_tr_sub = X_train[features]
        X_te_sub = X_test[features]
        
        # Escalamos para los jueces (sin leakage porque es split único)
        scaler = StandardScaler()
        X_tr_sub = pd.DataFrame(scaler.fit_transform(X_tr_sub), columns=X_tr_sub.columns, index=X_tr_sub.index)
        X_te_sub = pd.DataFrame(scaler.transform(X_te_sub), columns=X_te_sub.columns, index=X_te_sub.index)
        
        final_metrics = {'n_features': len(features)}

        # --- JUEZ 1: LINEAR (Logistic Regression) ---
        multi_mode = 'multinomial' if is_multiclass else 'ovr'
        judge_linear = LogisticRegression(
            solver='lbfgs', 
            #multi_class=multi_mode, 
            max_iter=self.config['judge_logreg_max_iter'],
            class_weight='balanced', 
            random_state=42
        )
        
        m_linear = self._calculate_judge_metrics(
            judge_linear, X_tr_sub, y_train, X_te_sub, y_test, 
            prefix="linear", is_multiclass=is_multiclass
        )
        final_metrics.update(m_linear)

        # --- JUEZ 2: NON-LINEAR (Random Forest) ---
        # Limitamos max_depth para que el juez sea exigente y no memorice
        judge_rf = RandomForestClassifier(
            n_estimators=self.config['judge_rf_n_estimators'], 
            max_depth=self.config['judge_rf_max_depth'], 
            class_weight='balanced', 
            random_state=42, 
            n_jobs=-1
        )
        
        m_rf = self._calculate_judge_metrics(
            judge_rf, X_tr_sub, y_train, X_te_sub, y_test, 
            prefix="rf", is_multiclass=is_multiclass
        )
        final_metrics.update(m_rf)

        return final_metrics

    # =========================================================================
    # 4. ORQUESTADOR (Run Competition)
    # =========================================================================
    def _run_single_selector(self, name, func, X_train, y_train, X_test, y_test, groups_train, is_multiclass):
        """
        Wrapper para ejecutar un selector individual con manejo de errores.
        Diseñado para ser usado tanto en modo secuencial como paralelo.
        
        :param name: Nombre del selector
        :param func: Función del selector a ejecutar
        :param X_train, y_train, X_test, y_test: Datos de entrenamiento y prueba
        :param groups_train: Grupos para CV
        :param is_multiclass: Si el problema es multiclase
        :return: Tupla (name, result_dict) o (name, None) si falla
        """
        try:
            # A. SELECCIÓN
            selected_feats = func(X_train, y_train, groups=groups_train)
            
            n_selected = len(selected_feats)
            self.logger.info(f"[{name}] Seleccionó {n_selected} features")
            
            # B. VALIDACIÓN PREVIA
            if n_selected == 0:
                self.logger.warning(f"[{name}] Cero features seleccionadas. Saltando evaluación.")
                return (name, None)
            
            # C. EVALUACIÓN (JUEZ DOBLE)
            metrics = self.evaluate_subset(
                selected_feats, X_train, y_train, X_test, y_test, 
                groups_train, is_multiclass
            )
            
            # Check de seguridad por si el Juez falló
            if metrics is None:
                self.logger.warning(f"[{name}] Falló la evaluación del Juez (Metrics is None).")
                return (name, None)
            
            # D. RESULTADO
            result = {
                "features": selected_feats,
                "metrics": metrics
            }
            
            return (name, result)
            
        except Exception as e:
            self.logger.error(f"[{name}] Falló: {str(e)}")
            return (name, None)
    
    def run_competition(self, df, target_col, group_col, is_multiclass=False, n_jobs=1, selectors='all', exclude_selectors=None):
        """
        ORQUESTADOR: Ejecuta selectores, evalúa con Doble Juez y guarda resultados.
        AUDITADO: Manejo correcto de grupos en selectores CV y control de errores nulos.
        
        :param df: DataFrame con features y target
        :param target_col: Nombre de la columna target
        :param group_col: Nombre de la columna de grupos (participantes)
        :param is_multiclass: Si el problema es multiclase (default: False para binario)
        :param n_jobs: Número de trabajos paralelos. 1=secuencial, -1=todos los cores, 2+=paralelo.
        :param selectors: Selectores a ejecutar. Opciones:
                          - 'all': Todos los selectores (default)
                          - 'fast': Solo selectores rápidos (Correlation, SelectKBest, Tree)
                          - 'medium': Selectores de velocidad media (Lasso, SVM, ElasticNet)
                          - 'slow': Selectores lentos (RFECV, SFS, Boruta, Genetic)
                          - Lista personalizada: ['Lasso (L1)', 'RFECV (RandomForest)', ...]
        :param exclude_selectors: Lista de selectores a excluir (opcional). Ej: ['Boruta', 'Genetic']
        
        EJEMPLOS:
        # Ejecutar solo selectores rápidos
        results = pipeline.run_competition(df, 'target_binary_risk', 'id_participant', selectors='fast')
        
        # Ejecutar selectores personalizados
        results = pipeline.run_competition(
            df, 'target_binary_risk', 'id_participant',
            selectors=['Lasso (L1)', 'RFECV (Random Forest)', 'Genetic']
        )
        
        # Ejecutar todos excepto los más lentos
        results = pipeline.run_competition(
            df, 'target_binary_risk', 'id_participant',
            exclude_selectors=['Genetic Algorithm', 'Boruta']
        )
        """
        # 1. Preparar Datos (Ahora devuelve X_train_scaled, etc.)
        X_train, X_test, y_train, y_test, groups_train = self.prepare_data(df, target_col, group_col)

        # Mapa de Selectores (Todos los disponibles)
        selectors_map_full = {
            # --- Rápidos / Filtros ---
            "Correlation Filter Pearson": self._run_correlation_pearson,
            "Correlation Filter Spearman": self._run_correlation_spearman,
            "SelectKBest (Mutual Info)": self._run_kbest_mi,
            "Tree Importance (Mean)": self._run_tree_importance,
            
            # --- Lineales / Geométricos ---
            "Lasso (L1)": self._run_lasso,
            "ElasticNet (L1+L2)": self._run_elasticnet,
            "SVM Linear (L1)": self._run_svm_linear,
            
            # --- Medium / Gradient Boosting ---
            "LightGBM Importance": self._run_lightgbm_importance,
            
            # --- Complejos / Iterativos ---
            "RFECV (Random Forest)": self._run_rfecv,
            "Boruta": self._run_boruta,
            "SVM Radial (Permutation)": self._run_svm_rbf,
            
            # --- Lentos / Avanzados ---
            "SFS (Forward)": self._run_sfs,
            "Genetic (CatBoost)": self._run_genetic
        }
        
        # FILTRAR SELECTORES según parámetros selectors y exclude_selectors
        selectors_map = self._filter_selectors(selectors_map_full, selectors, exclude_selectors)
        
        if not selectors_map:
            self.logger.error("No hay selectores para ejecutar después del filtrado. Abortando.")
            return pd.DataFrame()
        
        self.logger.info(f"Selectores a ejecutar: {list(selectors_map.keys())}")
        self.logger.info(f"Iniciando evaluación de {len(selectors_map)} métodos (n_jobs={n_jobs})...")
        
        # Limpiamos resultados previos
        self.results = {}
        
        # BRANCH 1: EJECUCIÓN SECUENCIAL (n_jobs=1)
        if n_jobs == 1:
            self.logger.debug("Modo secuencial: ejecutando selectores uno por uno")
            
            # Progress bar condicional (solo si tqdm está disponible)
            selectors_iter = selectors_map.items()
            if tqdm is not None:
                selectors_iter = tqdm(
                    selectors_iter, 
                    desc="Selectores", 
                    total=len(selectors_map),
                    unit="método",
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
                )
            
            for name, func in selectors_iter:
                self.logger.info(f"--- Método: {name} ---")
                name_result, result = self._run_single_selector(
                    name, func, X_train, y_train, X_test, y_test, groups_train, is_multiclass
                )
                
                if result is not None:
                    self.results[name_result] = result
        
        # BRANCH 2: EJECUCIÓN PARALELA (n_jobs > 1 o n_jobs = -1)
        else:
            self.logger.info(f"Modo paralelo: ejecutando selectores en {n_jobs if n_jobs > 0 else 'todos los'} cores")
            self.logger.warning("En modo paralelo, los logs pueden aparecer desordenados")
            
            # Ejecutar en paralelo con joblib
            # backend='loky' es más robusto para funciones complejas
            # verbose=10 muestra progress bar de joblib
            results_list = Parallel(n_jobs=n_jobs, backend='loky', verbose=0)(
                delayed(self._run_single_selector)(
                    name, func, X_train, y_train, X_test, y_test, groups_train, is_multiclass
                )
                for name, func in selectors_map.items()
            )
            
            # Recopilar resultados
            for name, result in results_list:
                if result is not None:
                    self.results[name] = result
                    self.logger.info(f"[{name}] Completado exitosamente")

        # 5. Guardar JSON Final
        self._save_results_json(target_col)
        
        # 6. Retornar DataFrame Resumen
        # Usamos list comprehension seguro para evitar errores si self.results está vacío
        if not self.results:
            self.logger.warning("No se generaron resultados válidos.")
            return pd.DataFrame()
            
        return pd.DataFrame.from_dict({k: v['metrics'] for k, v in self.results.items()}, orient='index')

    def _save_results_json(self, target_name):
            """
            Genera el JSON enriquecido, recuperando metadatos incluso si el nombre
            de la feature cambió durante la ingeniería (ej. _slope, _mean).
            """
            final_output = {}
            
            # Pre-cargar índices del diccionario para búsqueda rápida
            # Nos aseguramos de que sean strings
            dict_keys = [str(k) for k in self.meta_dict.index]
            
            for model_name, data in self.results.items():
                feats = data['features']
                
                # Enriquecer con Categoría/Subcategoría
                feat_details = []
                for f in feats:
                    info = {'name': f}
                    
                    # --- LÓGICA DE RECUPERACIÓN DE METADATOS (MATCHING INTELIGENTE) ---
                    matched_key = None
                    
                    # 1. Intento Directo (Match Exacto - Para variables estáticas)
                    if f in self.meta_dict.index:
                        matched_key = f
                    else:
                        # 2. Intento por Prefijo (Para variables derivadas: _mean, _slope, etc.)
                        candidates = [k for k in dict_keys if f.startswith(k)]
                        
                        if candidates:
                            # Ordenamos por longitud descendente para agarrar el más específico
                            candidates.sort(key=len, reverse=True)
                            
                            for cand in candidates:
                                suffix = f[len(cand):]
                                # Si no hay sufijo (match exacto) o el sufijo empieza con "_"
                                if not suffix or suffix.startswith('_'):
                                    matched_key = cand
                                    break
                    
                    # --- EXTRACCIÓN DE DATOS ---
                    if matched_key:
                        try:
                            row = self.meta_dict.loc[matched_key]
                            # Manejo si devuelve DataFrame (duplicados en diccionario) o Series
                            if isinstance(row, pd.DataFrame): 
                                row = row.iloc[0]
                                
                            info['original_base_name'] = matched_key
                            info['category'] = str(row['category'])
                            info['subcategory'] = str(row['subcategory'])
                            # Opcional: Theme si existe
                            if 'theme' in row: info['theme'] = str(row['theme'])
                            
                        except Exception as e:
                            info['error_meta'] = str(e)
                    else:
                        info['category'] = "Unknown"
                        info['subcategory'] = "Derived/Unknown"
                        
                    feat_details.append(info)
                    
                final_output[model_name] = {
                    'metrics': data['metrics'],
                    'feature_count': len(feats),
                    'selected_features_details': feat_details
                }
                
            # Crear directorio de salida organizado (mismo que CSVs y logs)
            output_dir = os.path.join('features', self.experiment_name)
            os.makedirs(output_dir, exist_ok=True)
            
            # Nombre del archivo con experiment_name Y target_name para identificación completa
            filename = os.path.join(output_dir, f"results_selectors_{target_name}_{self.experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
            
            # Convertir tipos de numpy a nativos para JSON
            def convert(o):
                # Enteros numpy
                if isinstance(o, (np.int8, np.int16, np.int32, np.int64)):
                    return int(o)
                # Flotantes numpy
                if isinstance(o, (np.float16, np.float32, np.float64)):
                    return float(o)
                # Booleanos numpy
                if isinstance(o, np.bool_):
                    return bool(o)
                # Arrays numpy (convertir a lista)
                if isinstance(o, np.ndarray):
                    return o.tolist()
                # Tipos genéricos de numpy
                if isinstance(o, np.generic):
                    return o.item()
                return o

            with open(filename, 'w') as f:
                json.dump(final_output, f, default=convert, indent=4)
            self.logger.info(f"Resultados detallados (con metadatos recuperados) guardados en: {filename}")
            
            # Guardar en la instancia para uso posterior (evita tener que leer el JSON)
            self.enriched_results = final_output
            
            # Exportar también a CSVs para análisis manual
            self._export_features_to_csv(target_name, final_output)

    def _export_features_to_csv(self, target_name, final_output):
        """
        Exporta las features seleccionadas a archivos CSV para análisis manual.
        Genera:
        1. CSV resumen: Matriz de selección (features x métodos)
        2. CSVs individuales: Features seleccionadas por cada método con metadatos
        
        Los archivos se guardan en: features/{experiment_name}/
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Crear directorio de salida (mismo que JSON para mantener todo organizado)
        output_dir = os.path.join('features', self.experiment_name)
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. CSV RESUMEN: Matriz de selección
        self.logger.info("Generando matriz de selección CSV...")
        
        # Recolectar todas las features únicas
        all_features = set()
        for model_data in final_output.values():
            for feat_info in model_data['selected_features_details']:
                all_features.add(feat_info['name'])
        
        # Crear matriz: cada fila es una feature, cada columna es un método
        summary_rows = []
        for feat in sorted(all_features):
            row = {
                'feature': feat,
                'selection_count': 0  # Cuántos métodos la seleccionaron
            }
            
            # Por cada método, marcar si seleccionó esta feature
            for method_name, model_data in final_output.items():
                selected_names = [f['name'] for f in model_data['selected_features_details']]
                if feat in selected_names:
                    row[method_name] = 'X'
                    row['selection_count'] += 1
                else:
                    row[method_name] = ''
            
            summary_rows.append(row)
        
        # Ordenar por selection_count descendente (features más votadas primero)
        summary_rows.sort(key=lambda x: x['selection_count'], reverse=True)
        
        # Guardar CSV resumen
        df_summary = pd.DataFrame(summary_rows)
        summary_filename = os.path.join(output_dir, f"f_summary_{target_name}_{self.experiment_name}_{timestamp}.csv")
        df_summary.to_csv(summary_filename, index=False)
        self.logger.info(f"Matriz de selección guardada: {summary_filename}")
        self.logger.debug(f"{len(all_features)} features únicas, {len(final_output)} métodos")
        
        # 2. CSVs INDIVIDUALES por método
        self.logger.info("Generando CSVs individuales por método...")
        
        for method_name, model_data in final_output.items():
            # Nombre seguro para archivo (remover caracteres especiales)
            safe_method = method_name.replace(' ', '_').replace('(', '').replace(')', '').replace('>', 'gt').replace('<', 'lt')
            
            # Convertir detalles a DataFrame
            features_details = model_data['selected_features_details']
            if not features_details:
                self.logger.debug(f"{method_name}: Sin features seleccionadas")
                continue
            
            df_method = pd.DataFrame(features_details)
            
            # Agregar métricas del modelo como columnas repetidas (para contexto)
            for metric_name, metric_value in model_data['metrics'].items():
                df_method[f'metric_{metric_name}'] = metric_value
            
            # Guardar
            method_filename = os.path.join(output_dir, f"{safe_method}_{target_name}_{self.experiment_name}_{timestamp}.csv")
            df_method.to_csv(method_filename, index=False)
            self.logger.debug(f"{method_name}: {len(features_details)} features → {method_filename}")
        
        self.logger.info(f"Exportación CSV completada: {len(final_output) + 1} archivos generados")
        self.logger.info(f"Archivos guardados en: {output_dir}/")

    # =========================================================================
    # 5. VISUALIZACIÓN
    # =========================================================================
    def analyze_pipeline_results(self, target_col, results_df=None):
        """
        Analiza los resultados del pipeline de selección de features.
        
        Parámetros:
        - target_col: Nombre de la columna target (requerido para localizar archivos JSON)
        - results_df: DataFrame con resultados de métricas (opcional, se genera desde self.results si no se provee)
        
        Retorna:
        - Dictionary con análisis detallado incluyendo:
            * top_30_features: Top 30 features más seleccionadas
            * consensus_features: Features seleccionadas por TODOS los selectores
            * theme_by_selector: Distribución de themes por selector
            * theme_totals: Totales de features por theme
            * selectors_features: Diccionario de features por selector
            * feature_counts: Conteo de frecuencia de cada feature
        """
        
        # Validación: Asegurar que hay resultados disponibles
        if not self.results:
            self.logger.warning("No hay resultados del pipeline. Ejecuta run_competition() primero.")
            return None
        
        # Validación: Asegurar que hay resultados enriquecidos disponibles
        if not hasattr(self, 'enriched_results') or not self.enriched_results:
            self.logger.error("No hay resultados enriquecidos. Asegúrate de ejecutar run_competition() completamente.")
            return None
        
        # Generar results_df si no se provee
        if results_df is None:
            results_df = pd.DataFrame.from_dict({k: v['metrics'] for k, v in self.results.items()}, orient='index')
        
        # 1. Usar directamente los resultados enriquecidos de la instancia
        # (Más eficiente y robusto que leer el JSON desde disco)
        pipeline_results = self.enriched_results
        self.logger.info(f"Análisis de resultados del Pipeline: {self.experiment_name}")
        
        # 2. Extraer features seleccionadas con su metadata
        selectors_features = {}
        selectors_features_metadata = {}  # Para guardar toda la info de category/theme
        
        for selector_name in results_df.index:
            try:
                if selector_name in pipeline_results:
                    # Extraer lista de features y sus detalles
                    features_details = pipeline_results[selector_name]['selected_features_details']
                    features_list = [f['name'] for f in features_details]
                    selectors_features[selector_name] = features_list
                    selectors_features_metadata[selector_name] = features_details
                else:
                    self.logger.warning(f"No se encontraron resultados para {selector_name}")
            except Exception as e:
                self.logger.warning(f"No se pudo cargar features para {selector_name}: {e}")
        self.logger.info(f"✅ Features cargadas")

        # 3. Contar frecuencia de features y construir metadata completa
        all_features_flat = [feat for features_list in selectors_features.values() for feat in features_list]
        feature_counts = Counter(all_features_flat)
        
        # Crear un diccionario con la metadata de cada feature (usando el primer selector que la tenga)
        feature_metadata = {}
        for selector_name, features_details in selectors_features_metadata.items():
            for feat_info in features_details:
                feat_name = feat_info['name']
                if feat_name not in feature_metadata:
                    feature_metadata[feat_name] = {
                        'category': feat_info.get('category', 'Unknown'),
                        'subcategory': feat_info.get('subcategory', 'Unknown'),
                        'theme': feat_info.get('theme', 'Unknown')
                    }
        
        # Top 30 features más repetidas con metadata del JSON
        top_30_features = feature_counts.most_common(30)
        top_30_df = pd.DataFrame(top_30_features, columns=['feature_name', 'count'])
        
        # Agregar metadata desde el diccionario construido
        top_30_df['theme'] = top_30_df['feature_name'].map(lambda x: feature_metadata.get(x, {}).get('theme', 'Unknown'))
        top_30_df['category'] = top_30_df['feature_name'].map(lambda x: feature_metadata.get(x, {}).get('category', 'Unknown'))
        top_30_df['subcategory'] = top_30_df['feature_name'].map(lambda x: feature_metadata.get(x, {}).get('subcategory', 'Unknown'))
        
        print("=" * 80)
        print("📊 TOP 30 FEATURES MÁS REPETIDAS EN TODOS LOS SELECTORES")
        print("=" * 80)
        print(f"Total de selectores: {len(selectors_features)}")
        print(f"Total de features únicas seleccionadas: {len(feature_counts)}")
        
        # Importar IPython display solo si está disponible (para notebooks)
        try:
            from IPython.display import display
            display(top_30_df)
        except ImportError:
            print(top_30_df)
        
        # 4. Features que aparecen en TODOS los selectores (Consenso Universal)
        print("\n" + "=" * 80)
        print("🌟 FEATURES SELECCIONADAS POR TODOS LOS SELECTORES (CONSENSO UNIVERSAL)")
        print("=" * 80)
        
        n_selectores = len(selectors_features)
        # Filtrar features que aparecen exactamente en todos los selectores
        consensus_features = [feat for feat, count in feature_counts.items() if count == n_selectores]
        
        if consensus_features:
            # Crear DataFrame con metadata completa
            consensus_rows = []
            for feat in sorted(consensus_features):
                row = {
                    'feature_name': feat,
                    'theme': feature_metadata.get(feat, {}).get('theme', 'Unknown'),
                    'category': feature_metadata.get(feat, {}).get('category', 'Unknown'),
                    'subcategory': feature_metadata.get(feat, {}).get('subcategory', 'Unknown'),
                    'selected_by': n_selectores  # Confirma que fue seleccionada por todos
                }
                consensus_rows.append(row)
            
            consensus_df = pd.DataFrame(consensus_rows)
            
            print(f"Total de features con consenso universal: {len(consensus_features)}")
            print(f"   (Seleccionadas por los {n_selectores} selectores)\n")
            
            try:
                from IPython.display import display
                display(consensus_df)
            except ImportError:
                print(consensus_df)
            
            # Estadísticas por theme de features consensuadas
            if len(consensus_df) > 0:
                print("\n📊 Distribución por Theme de Features Consensuadas:")
                theme_consensus = consensus_df['theme'].value_counts()
                print(theme_consensus)
        else:
            print(f"⚠️  No hay features seleccionadas por TODOS los {n_selectores} selectores.")
            consensus_df = pd.DataFrame()  # DataFrame vacío para retorno
        
        # 5. Análisis por Theme
        print("\n" + "=" * 80)
        print("🎨 ANÁLISIS POR THEME (TEMA)")
        print("=" * 80)
        
        # Contar features por theme en cada selector usando metadata del JSON
        theme_by_selector = {}
        
        for selector_name, features_details in selectors_features_metadata.items():
            # Contar themes en este selector
            themes = [f.get('theme', 'Unknown') for f in features_details]
            theme_counts = pd.Series(themes).value_counts()
            theme_by_selector[selector_name] = theme_counts
        
        # Crear DataFrame con conteos por selector y theme
        theme_selector_df = pd.DataFrame(theme_by_selector).fillna(0).astype(int)
        
        print("Distribución de Themes por Selector:")
        try:
            from IPython.display import display
            display(theme_selector_df)
        except ImportError:
            print(theme_selector_df)
        
        # 6. Totales por Theme usando metadata del JSON
        theme_totals = {}
        for features_details in selectors_features_metadata.values():
            themes = [f.get('theme', 'Unknown') for f in features_details]
            for theme in themes:
                theme_totals[theme] = theme_totals.get(theme, 0) + 1
        
        theme_totals_df = pd.DataFrame(list(theme_totals.items()), 
                                        columns=['theme', 'total_features']).sort_values('total_features', ascending=False)
        
        print("\n" + "-" * 80)
        print("📌 TOTALES DE FEATURES POR THEME (TODOS LOS SELECTORES):")
        print("-" * 80)
        try:
            from IPython.display import display
            display(theme_totals_df)
        except ImportError:
            print(theme_totals_df)
        
        # 7. Gráficos (solo si hay datos para graficar)
        print("\n" + "-" * 80)
        print("📊 GRÁFICOS PARA ANÁLISIS:")
        print("-" * 80)
        if len(selectors_features) > 0 and len(feature_counts) > 0:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # Gráfico 1: Top 30 features más repetidas
            ax1 = axes[0, 0]
            if len(top_30_df) > 0:
                top_30_df.sort_values('count', ascending=True).tail(15).plot(
                    x='feature_name', y='count', kind='barh', ax=ax1, color='steelblue', legend=False
                )
                ax1.set_title('Top 15 Features Más Seleccionadas (de Top 30)', fontsize=12, fontweight='bold')
                ax1.set_xlabel('Frecuencia de Selección')
                ax1.set_ylabel('Feature Name')
            else:
                ax1.text(0.5, 0.5, 'No hay features seleccionadas', ha='center', va='center', fontsize=12)
                ax1.set_title('Top 15 Features Más Seleccionadas (de Top 30)', fontsize=12, fontweight='bold')
            
            # Gráfico 2: Distribución de Themes totales
            ax2 = axes[0, 1]
            if len(theme_totals_df) > 0:
                theme_totals_df.sort_values('total_features', ascending=True).plot(
                    x='theme', y='total_features', kind='barh', ax=ax2, color='coral', legend=False
                )
                ax2.set_title('Total de Features Seleccionadas por Theme', fontsize=12, fontweight='bold')
                ax2.set_xlabel('Cantidad de Features')
                ax2.set_ylabel('Theme')
            else:
                ax2.text(0.5, 0.5, 'No hay themes para mostrar', ha='center', va='center', fontsize=12)
                ax2.set_title('Total de Features Seleccionadas por Theme', fontsize=12, fontweight='bold')
            
            # Gráfico 3: Heatmap de Themes por Selector
            ax3 = axes[1, 0]
            if len(theme_selector_df) > 0 and len(theme_selector_df.columns) > 0:
                sns.heatmap(theme_selector_df, annot=True, fmt='d', cmap='YlOrRd', ax=ax3, cbar_kws={'label': 'Cantidad'})
                ax3.set_title('Heatmap: Themes vs Selectores', fontsize=12, fontweight='bold')
                ax3.set_xlabel('Selector')
                ax3.set_ylabel('Theme')
                plt.setp(ax3.get_xticklabels(), rotation=45, ha='right', fontsize=8)
            else:
                ax3.text(0.5, 0.5, 'No hay datos para heatmap', ha='center', va='center', fontsize=12)
                ax3.set_title('Heatmap: Themes vs Selectores', fontsize=12, fontweight='bold')
            
            # Gráfico 4: Pie chart de Themes totales
            ax4 = axes[1, 1]
            if len(theme_totals_df) > 0:
                colors = plt.cm.Set3(range(len(theme_totals_df)))
                ax4.pie(theme_totals_df['total_features'], labels=theme_totals_df['theme'], 
                        autopct='%1.1f%%', colors=colors, startangle=90)
                ax4.set_title('Proporción de Features por Theme', fontsize=12, fontweight='bold')
            else:
                ax4.text(0.5, 0.5, 'No hay datos para pie chart', ha='center', va='center', fontsize=12)
                ax4.set_title('Proporción de Features por Theme', fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            plt.show()
        else:
            print("⚠️  No se generaron gráficos porque no hay features seleccionadas.")
        
        # 8. Resumen final
        summary = {
            'top_30_features': top_30_df,
            'consensus_features': consensus_df,  # Features en TODOS los selectores
            'theme_by_selector': theme_selector_df,
            'theme_totals': theme_totals_df,
            'selectors_features': selectors_features,
            'feature_counts': feature_counts
        }
        
        return summary

    def evaluate_selector_competition(self, model_preference='linear'):
        """
        Evalúa los resultados de la competencia de selectores aplicando filtros jerárquicos
        para determinar qué selectores aprobaron y cuáles no.
        
        ESTRATEGIA DE EVALUACIÓN:
        1. Filtro de Calidad (MCC): Descarta selectores con MCC cercano a 0 o bajo promedio
        2. Robustez (AUPRC): Maximiza la confiabilidad de alertas
        3. Eficiencia (AIC): Desempate por parsimonia (menos features, mejor)
        
        :param model_preference: Modelo para evaluar ('linear' para LogisticRegression, 
                                 'tree' para RandomForest). Default: 'linear'
        
        :return: Dictionary con:
                - 'approved': Lista de selectores que pasaron el filtro
                - 'rejected': Lista de selectores que NO pasaron el filtro
                - 'metrics_summary': DataFrame con métricas de todos los selectores
                - 'evaluation_criteria': Detalles de los criterios aplicados
        
        EJEMPLO:
        >>> pipeline = DepressionFeaturePipeline(dictionary_df)
        >>> results = pipeline.run_competition(df, 'binary_risk', 'id_participant')
        >>> evaluation = pipeline.evaluate_selector_competition(model_preference='linear')
        >>> print(f"Aprobados: {evaluation['approved']}")
        >>> print(f"Rechazados: {evaluation['rejected']}")
        """
        # --- VALIDACIONES ---
        if not self.results:
            self.logger.error("No hay resultados de competencia. Ejecuta run_competition() primero.")
            return None
        
        # Validar model_preference
        if model_preference not in ['linear', 'rf', 'tree']:
            self.logger.warning(f"model_preference '{model_preference}' no válido. Usando 'linear'.")
            model_preference = 'linear'
        
        # Seleccionar prefijo de métricas según modelo
        # Nota: 'tree' es un alias de 'rf' para compatibilidad
        if model_preference == 'linear':
            metric_prefix = 'linear'
        elif model_preference in ['rf', 'tree']:
            metric_prefix = 'rf'  # El prefijo real en las métricas es 'rf'
        else:
            metric_prefix = 'linear'  # Fallback
        
        # --- PREPARAR DATAFRAME DE MÉTRICAS ---
        metrics_df = pd.DataFrame.from_dict(
            {k: v['metrics'] for k, v in self.results.items()}, 
            orient='index'
        )
        
        # Agregar columna con número de features
        metrics_df['n_features'] = [len(v['features']) for v in self.results.values()]
        
        # Columnas clave para evaluación
        mcc_col = f'{metric_prefix}_mcc'
        auprc_col = f'{metric_prefix}_auprc'
        aic_col = f'{metric_prefix}_aic'
        
        # Validar que las columnas existen
        required_cols = [mcc_col, auprc_col, aic_col, 'n_features']
        missing_cols = [col for col in required_cols if col not in metrics_df.columns]
        if missing_cols:
            self.logger.error(f"Columnas faltantes en métricas: {missing_cols}")
            return None
        
        self.logger.info("📊 EVALUACIÓN DE SELECTORES - FILTROS JERÁRQUICOS")
        self.logger.info(f"Modelo de referencia: {model_preference.upper()}")
        self.logger.info(f"Total de selectores: {len(metrics_df)}")
        
        # --- PASO 1: FILTRO DE CALIDAD (MCC) ---
        self.logger.info("1️⃣  FILTRO DE CALIDAD: MCC (Matthews Correlation Coefficient)")
        
        # Calcular promedio y umbral
        mcc_mean = metrics_df[mcc_col].mean()
        mcc_std = metrics_df[mcc_col].std()
        mcc_threshold = max(0.05, mcc_mean - 0.5 * mcc_std)  # Mínimo 0.05 o media - 0.5*std
        
        self.logger.info(f"   MCC promedio: {mcc_mean:.4f}")
        self.logger.info(f"   MCC std: {mcc_std:.4f}")
        self.logger.info(f"   Umbral de aceptación: {mcc_threshold:.4f}")
        self.logger.info(f"   Criterio: MCC >= {mcc_threshold:.4f}")
        
        # Filtrar selectores por MCC
        approved_mcc = metrics_df[metrics_df[mcc_col] >= mcc_threshold].copy()
        rejected_mcc = metrics_df[metrics_df[mcc_col] < mcc_threshold].copy()
        
        # --- PASO 2: ORDENAMIENTO POR ROBUSTEZ (AUPRC) ---
        if len(approved_mcc) == 0:
            self.logger.warning("\n⚠️  NINGÚN SELECTOR PASÓ EL FILTRO DE MCC")
            self.logger.warning("    Considera revisar los datos o relajar el umbral.")
            
            # Guardar resultados vacíos en atributos
            self.approved_selectors = []
            self.rejected_selectors = list(metrics_df.index)
            
            return {
                'approved': [],
                'rejected': list(metrics_df.index),
                'metrics_summary': metrics_df.sort_values(mcc_col, ascending=False),
                'evaluation_criteria': {
                    'mcc_threshold': mcc_threshold,
                    'mcc_mean': mcc_mean,
                    'model_preference': model_preference
                }
            }
        
        self.logger.info("2️⃣  ORDENAMIENTO POR ROBUSTEZ: AUPRC (Area Under Precision-Recall)")
        # Ordenar por AUPRC descendente (mayor AUPRC = más confiable)
        approved_mcc_sorted = approved_mcc.sort_values(auprc_col, ascending=False)
        
        auprc_max = approved_mcc_sorted[auprc_col].max()
        auprc_min = approved_mcc_sorted[auprc_col].min()
        
        self.logger.info(f"   AUPRC máximo: {auprc_max:.4f}")
        self.logger.info(f"   AUPRC mínimo: {auprc_min:.4f}")
        self.logger.info(f"   Rango: {auprc_max - auprc_min:.4f}")
        
        # --- PASO 3: ANÁLISIS DE EFICIENCIA (AIC y N_Features) ---
        self.logger.info("3️⃣  DESEMPATE POR EFICIENCIA: AIC y N_Features")
        
        # Ordenar por AUPRC (desc), luego AIC (asc), luego n_features (asc)
        final_ranking = approved_mcc_sorted.sort_values(
            by=[auprc_col, aic_col, 'n_features'],
            ascending=[False, True, True]  # AUPRC↓, AIC↑, n_features↑
        )
        
        self.logger.info("   Criterio de desempate:")
        self.logger.info("      1. Maximizar AUPRC (↑)")
        self.logger.info("      2. Minimizar AIC (↓)")
        self.logger.info("      3. Minimizar N_Features (↓)")
        
        # Crear tabla de ranking para display
        ranking_display = final_ranking[[mcc_col, auprc_col, aic_col, 'n_features']].copy()
        ranking_display['Rank'] = range(1, len(ranking_display) + 1)
        ranking_display = ranking_display[['Rank', mcc_col, auprc_col, aic_col, 'n_features']]
        ranking_display.columns = ['Rank', 'MCC', 'AUPRC', 'AIC', 'N_Features']
    
        # --- GUARDAR EN ATRIBUTOS DE LA INSTANCIA ---
        self.approved_selectors = list(final_ranking.index)
        self.rejected_selectors = list(rejected_mcc.index)
        self.selector_ranking = final_ranking
        
        self.logger.info(f"✅ Evaluación completada:")
        self.logger.info(f"   • Aprobados guardados en: self.approved_selectors")
        self.logger.info(f"   • Rechazados guardados en: self.rejected_selectors")
        self.logger.info(f"   • Ranking completo en: self.selector_ranking")
        
        # Resumen estadístico
        print("\n\n📊 RESUMEN ESTADÍSTICO")
        print(f"   Total evaluados:     {len(metrics_df)}")
        print(f"   ✅ Aprobados (MCC):  {len(approved_mcc)}")
        print(f"   ❌ Rechazados (MCC): {len(rejected_mcc)}")
        print(f"\n   Mejor selector:      {final_ranking.index[0]}")
        print(f"      • MCC:       {final_ranking.iloc[0][mcc_col]:.4f}")
        print(f"      • AUPRC:     {final_ranking.iloc[0][auprc_col]:.4f}")
        print(f"      • AIC:       {final_ranking.iloc[0][aic_col]:.2f}")
        print(f"      • Features:  {int(final_ranking.iloc[0]['n_features'])}")
        
        # Mostrar Selectores aprobados
        # Mostrar 
        try:
            print("\n✅ SELECTORES APROBADOS:")
            from IPython.display import display
            print(f"Modelo evaluador: {model_preference.upper()}")
            display(ranking_display)
        except ImportError:
            print(ranking_display.to_string())

        # Mostrar selectores rechazados
        if len(rejected_mcc) > 0:
            print("❌ SELECTORES RECHAZADOS (MCC Insuficiente):")
            rejected_display = rejected_mcc[[mcc_col, auprc_col, aic_col, 'n_features']].copy()
            rejected_display.columns = ['MCC', 'AUPRC', 'AIC', 'N_Features']
            try:
                from IPython.display import display
                display(rejected_display)
            except ImportError:
                print(rejected_display.to_string())

        # --- RETORNAR RESUMEN ---
        return {
            'approved': self.approved_selectors,
            'rejected': self.rejected_selectors,
            'metrics_summary': metrics_df.sort_values(mcc_col, ascending=False),
            'ranking': final_ranking,
            'evaluation_criteria': {
                'mcc_threshold': mcc_threshold,
                'mcc_mean': mcc_mean,
                'mcc_std': mcc_std,
                'model_preference': model_preference,
                'metric_prefix': metric_prefix
            }
        }

def set_config_2():
    """
    Actualiza el diccionario de configuración con nuevos parámetros por defecto.
    Mantiene los valores existentes si ya están definidos.
    """
    params_selectos = {
        # --- Cross-Validation ---
        'cv_n_splits': 3,
                
        # --- Lasso ---
        'lasso_C': 0.01,         # Antes 0.1
                
        # --- RFECV ---
        'rfecv_n_estimators': 100,  # Antes 50
        'rfecv_max_depth': 3,       # Antes 5
        'rfecv_step': 0.15,         # Antes 0.05
        'rfecv_min_features': 25,    # Antes 5
                
        # --- SFS ---
        'sfs_tol': 0.0005,       # Antes 0.001
        'sfs_max_iter': 1000,
                
        # --- Boruta ---
        'boruta_n_estimators': 100,
        'boruta_max_depth': 10,     # Antes 5
        'boruta_max_iter': 100,     # Antes 50
                
        # --- Genetic Algorithm ---
        'genetic_population_size': 100,     # Antes 30
        'genetic_crossover_prob': 0.5,
        'genetic_mutation_prob': 0.5,       # Antes 0.1
        'genetic_generations': 40,          # Antes 20
        'genetic_tournament_size': 10,       # Antes 3
        'genetic_catboost_iterations': 50,
        'genetic_catboost_depth': 3,        # Antes 5
        'genetic_catboost_learning_rate': 0.1,
        'genetic_catboost_l2_leaf_reg': 15.0,    # Antes 3.0
                
        # --- SelectKBest ---
        'kbest_k_max': 50,          # Antes 25
        'kbest_k_min': 25,          # Antes 5
        'kbest_k_ratio': 0.3,
                
        # --- Tree Importance ---
        'tree_n_estimators': 150,       # Antes 100
        'tree_percentile': 70,          # Antes 75
        'tree_min_features': 25,        # Antes 10
                
        # --- LightGBM ---
        'lightgbm_n_estimators': 100,
        'lightgbm_max_depth': 5,
        'lightgbm_learning_rate': 0.1,
        'lightgbm_num_leaves': 25,      # Antes 31
        'lightgbm_min_child_samples': 20,
        'lightgbm_reg_alpha': 0.1,      # Antes 0.0
        'lightgbm_reg_lambda': 0.1,     # Antes 0.0
        'lightgbm_percentile': 95,      # Antes 75
        'lightgbm_min_features': 25,    # Antes 10
                
        # --- Correlation Filter ---
        'correlation_threshold': 0.5,   # Antes 0.6
                
        # --- SVM Linear ---
        'svm_linear_C': 0.01,
        'svm_linear_max_iter': 2000,
                
        # --- SVM RBF ---
        'svm_rbf_n_repeats': 5,
                
        # --- ElasticNet ---
        'elasticnet_l1_ratio': 0.5,
        'elasticnet_C': 0.1,
        'elasticnet_max_iter': 2000,
                
        # --- Evaluador (Judge) ---
        'judge_logreg_max_iter': 3000,
        'judge_rf_n_estimators': 200,
        'judge_rf_max_depth': 15        # Antes 12

    }
    return params_selectos
