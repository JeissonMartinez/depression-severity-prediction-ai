# =========================================================================
# LIBRERÍAS IMPORTADAS
# =========================================================================

# Básicas para manejo de datos
import pandas as pd
import numpy as np
import json
import os
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import joblib
from joblib import Parallel, delayed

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
    Pipeline de competencia de selectores de features para predicción de riesgo de depresión.
    
    EJEMPLO DE USO:
    
    # 1. Uso básico (verbose=True por defecto, logs con timestamp)
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_baseline")
    results = pipeline.run_competition(df, target_col='target_binary_risk', group_col='id_participant')
    # Output: 2026-01-20 14:30:15 [INFO] Iniciando preparación para target: 'target_binary_risk'
    
    # 2. Modo silencioso (solo WARNING/ERROR en consola, DEBUG en archivo)
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_silent", verbose=False)
    results = pipeline.run_competition(df, target_col='target_binary_risk', group_col='id_participant')
    
    # 3. Uso con configuración personalizada
    custom_config = {
        'cv_n_splits': 5,                # Más folds para CV más robusto
        'genetic_generations': 20,       # Más generaciones para mejor búsqueda
        'tree_percentile': 80,           # Más selectivo (top 20%)
        'correlation_threshold': 0.90    # Correlación más estricta
    }
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_custom", config=custom_config)
    results = pipeline.run_competition(df, target_col='target_binary_risk', group_col='id_participant')
    
    # 4. Configurar logging con nivel DEBUG en consola
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_debug")
    pipeline.setup_logging(level=logging.DEBUG)  # Ver detalles de cada selector
    results = pipeline.run_competition(df, target_col='target_binary_risk', group_col='id_participant')
    
    # 5. Ejecución paralela (acelerar pipeline con múltiples cores)
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_fast")
    results = pipeline.run_competition(
        df, target_col='target_binary_risk', group_col='id_participant', 
        n_jobs=4  # Usar 4 cores en paralelo
    )
    
    # 6. Ejecución paralela máxima (usar todos los cores disponibles)
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_ultra_fast")
    results = pipeline.run_competition(
        df, target_col='target_binary_risk', group_col='id_participant', 
        n_jobs=-1  # -1 = todos los cores disponibles
    )
    
    # 7. Logging con archivo personalizado adicional
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_prod")
    pipeline.setup_logging(log_file="custom_logs/production_run.log")
    results = pipeline.run_competition(df, target_col='target_binary_risk', group_col='id_participant')
    
    # 8. Selección de selectores por grupo (solo rápidos para pruebas)
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_quick_test")
    results = pipeline.run_competition(
        df, target_col='target_binary_risk', group_col='id_participant',
        selectors='fast'  # Solo: Correlation, SelectKBest, Tree Importance
    )
    
    # 9. Selección de selectores por grupo (solo lentos para análisis profundo)
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_deep_analysis")
    results = pipeline.run_competition(
        df, target_col='target_binary_risk', group_col='id_participant',
        selectors='slow'  # Solo: RFECV, SFS, Boruta, Genetic
    )
    
    # 10. Lista personalizada de selectores
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_custom_selectors")
    results = pipeline.run_competition(
        df, target_col='target_binary_risk', group_col='id_participant',
        selectors=['Lasso (L1)', 'RFECV (RandomForest)', 'Genetic Algorithm']
    )
    
    # 11. Todos los selectores excepto algunos (exclusión)
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_no_slow")
    results = pipeline.run_competition(
        df, target_col='target_binary_risk', group_col='id_participant',
        exclude_selectors=['Genetic Algorithm', 'Boruta']  # Excluir los más lentos
    )
    
    # 12. Consultar selectores disponibles
    pipeline = DepressionFeaturePipeline(dictionary_df, experiment_name="exp_info")
    print("Selectores rápidos:", pipeline.get_available_selectors('fast'))
    print("Todos los selectores:", pipeline.get_available_selectors())
    
    CARACTERÍSTICAS:
    - Logs automáticos en features/{experiment_name}/logs/pipeline_YYYYMMDD_HHMMSS.log
    - Progress bar automática si tqdm está instalado (solo en modo secuencial)
    - Paralelización opcional con n_jobs (1=secuencial, >1=paralelo, -1=todos los cores)
    - Si tqdm no está disponible, funciona sin progress bar
    - Exports automáticos: JSON + CSVs en features/{experiment_name}/
    - Selección flexible de selectores (grupos predefinidos o lista personalizada)
    
    NOTA PARALELIZACIÓN:
    - n_jobs=1 (default): Secuencial, logs ordenados, progress bar visible
    - n_jobs>1 o -1: Paralelo, logs pueden desordenarse, más rápido en datasets grandes
    - La paralelización es más efectiva con 10+ selectores y datasets >5000 muestras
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
            'correlation_threshold': 0.85,
            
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
            "Correlation Filter Pearson (>0.85)",
            "Correlation Filter Spearman (>0.85)",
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
            'Correlation Filter (Pearson)': 'Correlation Filter Pearson (>0.85)',
            'Correlation Filter (Spearman)': 'Correlation Filter Spearman (>0.85)',
            'Correlation Filter': 'Correlation Filter Pearson (>0.85)',  # Backward compatibility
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
                'Correlation Filter (Pearson)': 'Correlation Filter Pearson (>0.85)',
                'Correlation Filter (Spearman)': 'Correlation Filter Spearman (>0.85)',
                'Correlation Filter': 'Correlation Filter Pearson (>0.85)',  # Backward compatibility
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
        Divide y escala los datos respetando la integridad del participante.
        """
        self.logger.info(f"Iniciando preparación para target: '{target_col}'")
        
        # Filtrar columnas numéricas (excluyendo metadatos)
        cols_exclude = [
                        # --- Metadata
                        group_col, 'month', 'quarter', 
                        # --- Respuestas Futuras (Leakage_future)
                        'phq9_cat_end', 
                        'phq9_score_end', 
                        'phq9_cat_delta', 
                        'phq9_change_direction',
                        # --- Baseline clínico
                        'phq9_score_start',
                        #'phq9_cat_start', 
                        # --- Target Feature
                        target_col
                        ]
        
        # Selección de features numéricas
        features = [c for c in df.columns if c not in cols_exclude and np.issubdtype(df[c].dtype, np.number)]
        
        X = df[features]
        y = df[target_col]
        groups = df[group_col]
        
        # *** CRÍTICO: ELIMINAR FILAS CON NaN ***
        null_counts = X.isnull().sum()
        total_nulls = null_counts.sum()
        
        if total_nulls > 0:
            self.logger.warning(f"{total_nulls} valores NaN encontrados. Eliminando filas...")
            # Eliminar filas con NaN manteniendo sincronización
            mask_valid = ~X.isnull().any(axis=1)
            X = X[mask_valid].reset_index(drop=True)
            y = y[mask_valid].reset_index(drop=True)
            groups = groups[mask_valid].reset_index(drop=True)
            self.logger.info(f"Después de eliminar NaN: {len(X)} muestras restantes")
        
        # Validar distribución de clases (advertencia si hay desbalance extremo)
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
        self.logger.info(f"Número de grupos únicos: {n_unique_groups}")
        
        if n_unique_groups < 10:
            self.logger.warning(f"Solo {n_unique_groups} grupos disponibles. CV grupal puede ser inestable.")

        # Group Split - IMPORTANTE: usar .values en lugar de .iloc para evitar problemas de índices
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X, y, groups))

        # Usar .iloc es seguro aquí porque reset_index(drop=True) ya reseteo los índices a 0,1,2...
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        groups_train = groups.iloc[train_idx].reset_index(drop=True)
        
        # NOTA: NO escalamos aquí para evitar data leakage en CV interno de selectores
        # Cada selector manejará su propio escalado según necesite
        self.logger.info(f"Datos SIN escalar (cada selector manejará su escalado). Train shape: {X_train.shape}, Test shape: {X_test.shape}")
        self.logger.debug(f"Grupos en train: {groups_train.nunique()}, Test: {groups.iloc[test_idx].nunique()}")
        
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
            "Correlation Filter Pearson (>0.85)": self._run_correlation_pearson,
            "Correlation Filter Spearman (>0.85)": self._run_correlation_spearman,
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
    def visualize_comparison(self):
        """Genera gráficos comparativos de los modelos (Lineal vs RF)."""
        if not self.results:
            self.logger.warning("No hay resultados para visualizar.")
            return

        metrics_df = pd.DataFrame.from_dict({k: v['metrics'] for k, v in self.results.items()}, orient='index')
        
        # Ordenar por el promedio de MCC de ambos jueces (Consenso)
        # Si rf_mcc existe, lo promediamos, si no, solo linear
        if 'rf_mcc' in metrics_df.columns:
            metrics_df['mean_mcc'] = (metrics_df['linear_mcc'] + metrics_df['rf_mcc']) / 2
        else:
            metrics_df['mean_mcc'] = metrics_df['linear_mcc']
            
        metrics_df = metrics_df.sort_values('mean_mcc', ascending=False)

        # Plot 1: MCC Comparativo (Lineal vs RF)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Preparamos datos para seaborn (melt)
        cols_mcc = ['linear_mcc', 'rf_mcc'] if 'rf_mcc' in metrics_df.columns else ['linear_mcc']
        plot_data = metrics_df[cols_mcc].reset_index().melt(id_vars='index', var_name='Judge', value_name='MCC')
        
        sns.barplot(x='index', y='MCC', hue='Judge', data=plot_data, ax=axes[0], palette='muted')
        axes[0].set_title("Calidad de Predicción (MCC): Lineal vs Random Forest")
        axes[0].tick_params(axis='x', rotation=90)
        axes[0].set_xlabel("Selector")
        
        # Plot 2: AUPRC (Usamos el del Juez RF que suele ser más realista en complejas)
        if 'rf_auprc' in metrics_df.columns:
            sns.barplot(x=metrics_df.index, y='rf_auprc', data=metrics_df, ax=axes[1], palette='magma')
            axes[1].set_title("AUPRC (Juez Random Forest)")
        else:
            sns.barplot(x=metrics_df.index, y='linear_auprc', data=metrics_df, ax=axes[1], palette='magma')
            axes[1].set_title("AUPRC (Juez Lineal)")
        axes[1].tick_params(axis='x', rotation=90)
        
        # Plot 3: Eficiencia (AIC Lineal vs N Features)
        # Usamos AIC Lineal porque RF no tiene AIC
        if 'linear_aic' in metrics_df.columns:
            sns.scatterplot(data=metrics_df, x='n_features', y='linear_aic', hue=metrics_df.index, s=200, ax=axes[2])
            axes[2].set_title("Eficiencia: AIC (Lineal) vs # Features")
            axes[2].set_ylabel("AIC (Menor es mejor)")
        
        plt.tight_layout()
        plt.show()