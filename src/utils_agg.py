'''
Docstring para utils_agg

En este archivo se definen funciones de utilidad para agregaciones de datos.

'''
import numpy as np
import pandas as pd
from scipy.stats import linregress

# ----- Definición de Operaciones Personalizadas
def slope(series):
    """Calcula la pendiente de la tendencia trimestral (Mes 1, 2, 3)"""
    y = series.values
    # Si hay nulos que KNN no arregló o faltan meses, retornamos NaN
    if len(y) < 2 or np.isnan(y).any():
        return np.nan
    # X siempre es [0, 1, 2] (o los meses relativos)
    x = np.arange(len(y))
    # Retornamos la pendiente (slope)
    return linregress(x, y).slope

# ----- Lista de funciones disponibles
CUSTOM_OPERATIONS = {
    'slope': slope,
    'mean': 'mean',
    'std': 'std',
    'sum': 'sum',
    'max': 'max',
    'min': 'min',
    'first': 'first',
    'last': 'last'
}

# ----- Motor de Reglas
def definir_estrategia_agregacion(row):
    """
    Recibe una fila del DictionaryFeatures y devuelve la lista de operaciones a aplicar.
    """
    feat = row['feature_name']
    cat = row['category']
    subcat = row['subcategory']
    
    # --- REGLA 0: TARGETS (Intocables) ---
    if 'phq9' in feat:
        if 'start' in feat: return ['first']
        if 'end' in feat: return ['last']
        return ['max']

    # --- REGLA 1: ESTÁTICAS ---
    if cat == 'Demographic' and subcat == 'Static':
        return ['first']

    # --- REGLA 2: STATISTICS ---
    if subcat == 'Statistics':
        # Conteos (Días malos, eventos raros) -> Suma y Picos
        if 'count' in feat or 'days' in feat:
            return ['sum', 'max']
        
        # Variabilidad (IQRs, Rangos) -> Promedio y Tendencia
        if 'iqr' in feat or 'range' in feat:
            return ['mean', 'slope']
            
        # Magnitud Continua (Duración sueño, Pasos) -> Nivel, Inestabilidad y Tendencia
        return ['mean', 'std', 'slope']

    # --- REGLA 3: LINEAR REGRESSION (Coeficientes mensuales) ---
    if subcat == 'Linear_Regression':
        if '_coeff' in feat:
            return ['mean', 'slope'] # ¿La tendencia mejora o empeora?
        if '_score' in feat:
            return ['mean', 'min']   # Estabilidad promedio y "mes de crisis"
        if '_intercept' in feat:
            return ['mean']
    
    # --- REGLA 4: DEMOGRAPHIC DYNAMIC (Eventos y Cambios) ---
    if cat == 'Demographic' and subcat == 'Dynamic':
        # Sub-caso: Estado de "No Tratamiento" (med_nonmed_dnu)
        # Es un estado, no un evento puntual.
        if 'dnu' in feat:
            # last: ¿Terminó el trimestre sin tratamiento?
            # mean: ¿Qué proporción del trimestre estuvo sin tratamiento?
            return ['last', 'mean']
            
        # Caso General: Eventos (Starts, Stops, Life Changes)
        # max: ¿Ocurrió el evento al menos una vez? (Flag Binario Trimestral)
        # sum: ¿Cuántos meses reportó el evento? (Intensidad/Recurrencia)
        return ['max', 'sum']

    # Default para cualquier cosa que se nos escape
    return ['mean']


# ----- El Control de las Decisiones de Agregación
def control_agregaciones(feature_dict):
    """
    Dado un DataFrame con las features, define y audita las estrategias de agregación.
    feature_dict: DataFrame con columnas ['feature_name', 'category', 'subcategory']

    Retorna: DataFrame con aggregation_map  
    """        
    # Aplicamos la función a todo el diccionario
    feature_dict['aggs_list'] = feature_dict.apply(definir_estrategia_agregacion, axis=1)

    # Creamos el Mapa Maestro para Pandas
    # Formato: {'feature_A': ['mean', 'std'], 'feature_B': ['sum']}
    aggregation_map = dict(zip(feature_dict['feature_name'], feature_dict['aggs_list']))

    # AUDITORÍA: Ver qué decidimos antes de ejecutar
    print("--- Auditoría de Estrategia ---")
    print(feature_dict[['feature_name', 'subcategory', 'aggs_list']].head(20))

    return aggregation_map
    # Tip: guardar esto en un CSV para revisarlo con calma
    # feature_dict[['feature_name', 'aggs_list']].to_csv('control_de_agregaciones.csv')


# ------ Función Principal de Transformación
def generar_dataset_trimestral_avanzado(df_clean, agg_map):
    """
    Ejecuta la agregación usando el mapa de reglas.
    """
    print("--- INICIANDO AGREGACIÓN TRIMESTRAL AVANZADA ---")
    df_agregado = df_clean.copy()
    
    # Crear Quarter
    df_agregado['quarter'] = (df_agregado['month'] - 1) // 3 + 1
    
    # Filtrar el mapa para usar solo columnas presentes en el df
    # Y convertir strings 'slope' en la función real
    valid_agg_map = {}
    for k, v in agg_map.items():
        if k in df_agregado.columns:
            # Reemplazar 'slope' por la función slope
            valid_agg_map[k] = [slope if op == 'slope' else op for op in v]
    
    # Agrupar
    print(f"Procesando {len(df_clean)} filas mensuales...")
    df_grouped = df_agregado.groupby(['id_participant', 'quarter']).agg(valid_agg_map)
    
    # Aplanar columnas (Flatten MultiIndex)
    new_cols = []
    for col, stat in df_grouped.columns:
        # Si la operación es una función (slope), obtener su nombre
        stat_name = stat if isinstance(stat, str) else stat.__name__
        
        if stat_name in ['first', 'last', 'max'] and ('phq9' in col or 'race' in col or 'sex' in col):
            # Mantener nombre original para targets y estáticas puras
            new_cols.append(col)
        else:
            # Crear nombre compuesto: steps_mean, steps_slope
            new_cols.append(f"{col}_{stat_name}")
            
    df_grouped.columns = new_cols
    df_grouped = df_grouped.reset_index()
    
    return df_grouped