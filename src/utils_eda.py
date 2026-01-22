import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.graph_objects as go # Necesario para Sankey (pip install plotly)

# ==========================================
# 1. GENERACIÓN DE VARIABLES DE TARGET
# ==========================================

def agregar_columna_cambio_phq9(df):
    """
    Genera columnas de target para análisis y modelado.
    
    Creates:
    - 'phq9_change_direction': Texto (Para EDA visual) -> 'Mejoró', 'Igual', 'Empeoró'
    - 'target_binary_risk': Entero (Para Modelado de Alerta) -> 1 (Empeoró), 0 (Resto)
    - 'phq9_cat_delta': Entero (Cambio neto de categoría)
    """
    df_out = df.copy()
    
    # 1. Delta Numérico (Fin - Inicio)
    # Ej: Inicio(2) -> Fin(4) = +2 (Empeoró)
    # Ej: Inicio(3) -> Fin(1) = -2 (Mejoró)
    df_out['phq9_cat_delta'] = df_out['phq9_cat_end'] - df_out['phq9_cat_start']
    
    # 2. Etiqueta de Texto (Para Visualización - EDA)
    condiciones = [
        (df_out['phq9_cat_delta'] < 0), # Mejoró
        (df_out['phq9_cat_delta'] > 0), # Empeoró
        (df_out['phq9_cat_delta'] == 0) # Igual
    ]
    etiquetas = ['Mejoró', 'Empeoró', 'Igual']
    df_out['phq9_change_direction'] = np.select(condiciones, etiquetas, default='Error')
    
    # 3. Target Binario para Alertas (Para el Modelo Predictivo)
    # 1 = ALERTA (Empeoró), 0 = CONTROL (Mejoró o Igual)
    df_out['target_binary_risk'] = (df_out['phq9_change_direction'] == 'Empeoró').astype(int)
    
    return df_out

# ==========================================
# 2. VISUALIZACIONES DIMENSIÓN 1 (DINÁMICA)
# ==========================================

def plot_matriz_transicion(df, title="Matriz de Transición PHQ-9 (Trimestral)"):
    """
    Genera un Heatmap que muestra cuántos pacientes pasaron de una categoría a otra.
    Eje X: Categoría Final
    Eje Y: Categoría Inicial
    """
    # Crear tabla de contingencia (crosstab)
    trans_matrix = pd.crosstab(
        df['phq9_cat_start'], 
        df['phq9_cat_end'], 
        normalize='index' # Normalizar por fila (para ver % de probabilidad de transición)
    ) * 100 # Pasar a porcentaje
    
    # Tabla de conteos absolutos (para las anotaciones)
    counts_matrix = pd.crosstab(df['phq9_cat_start'], df['phq9_cat_end'])
    
    # Crear etiquetas combinadas: "25% \n (n=120)"
    labels = (np.asarray(["{0:.1f}%\n(n={1})".format(pct, cnt)
                          for pct, cnt in zip(trans_matrix.values.flatten(), 
                                              counts_matrix.values.flatten())])
             ).reshape(trans_matrix.shape)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        trans_matrix, 
        annot=labels, 
        fmt="", 
        cmap="YlOrRd", 
        cbar_kws={'label': 'Probabilidad de Transición (%)'},
        linewidths=1,
        linecolor='white'
    )
    
    plt.title(title, fontsize=14)
    plt.ylabel("Categoría INICIAL del Trimestre")
    plt.xlabel("Categoría FINAL del Trimestre")
    plt.tight_layout()
    plt.show()

def plot_distribucion_cambios(df):
    """
    Gráfico de barras mostrando el balance de Mejoría vs Empeoramiento.
    """
    plt.figure(figsize=(8, 5))
    
    # Orden lógico
    order = ['Mejoró', 'Igual', 'Empeoró']
    
    # Paleta semántica: Verde=Mejoró, Gris=Igual, Rojo=Empeoró
    palette = {'Mejoró': '#2ecc71', 'Igual': '#95a5a6', 'Empeoró': '#e74c3c'}
    
    ax = sns.countplot(x='phq9_change_direction', data=df, order=order, palette=palette)
    
    # Añadir porcentajes encima de las barras
    total = len(df)
    for p in ax.patches:
        percentage = '{:.1f}%'.format(100 * p.get_height()/total)
        x = p.get_x() + p.get_width()/2
        y = p.get_height()
        ax.annotate(percentage, (x, y), ha='center', va='bottom', fontsize=12, fontweight='bold')
        
    plt.title("Balance Global de Cambios Trimestrales", fontsize=14)
    plt.xlabel("Dirección del Cambio")
    plt.ylabel("Cantidad de Trimestres")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

def plot_sankey_simple(df):
    """
    Genera un diagrama de Sankey interactivo usando Plotly.
    Muestra el flujo de Start -> End.
    """
    # Agrupar datos para el flujo
    flujo = df.groupby(['phq9_cat_start', 'phq9_cat_end']).size().reset_index(name='count')
    
    # Definir etiquetas (Categorías 0 a 4 o 0 a 5 según tus datos)
    # Asumimos que cat start y end tienen los mismos valores posibles
    all_cats = sorted(list(set(df['phq9_cat_start'].unique()) | set(df['phq9_cat_end'].unique())))
    label_map = {cat: i for i, cat in enumerate(all_cats)}
    
    # Nodos origen (Start) y destino (End)
    # Para Sankey, los nodos destino deben tener índices diferentes a los origen si queremos columnas separadas visualmente,
    # pero Plotly lo maneja por capas. Una forma fácil es usar índices 0-N para Start y N+1-M para End.
    
    n_cats = len(all_cats)
    labels = [f"Inicio: Cat {c}" for c in all_cats] + [f"Fin: Cat {c}" for c in all_cats]
    
    source = flujo['phq9_cat_start'].map(label_map).tolist()
    target = (flujo['phq9_cat_end'].map(label_map) + n_cats).tolist() # Offset para columna derecha
    value = flujo['count'].tolist()
    
    # Colores de enlaces (opcional: rojo si sube, verde si baja)
    colors = []
    for s, t in zip(flujo['phq9_cat_start'], flujo['phq9_cat_end']):
        if t > s: colors.append('rgba(231, 76, 60, 0.4)')   # Rojo (Empeoró)
        elif t < s: colors.append('rgba(46, 204, 113, 0.4)') # Verde (Mejoró)
        else: colors.append('rgba(149, 165, 166, 0.2)')      # Gris (Igual)

    fig = go.Figure(data=[go.Sankey(
        node = dict(
          pad = 15,
          thickness = 20,
          line = dict(color = "black", width = 0.5),
          label = labels,
          color = "blue"
        ),
        link = dict(
          source = source,
          target = target,
          value = value,
          color = colors
      ))])

    fig.update_layout(title_text="Flujo de Pacientes entre Trimestres (Diagrama de Sankey)", font_size=10)
    fig.show()

# ==========================================

def plot_top_correlaciones(df, target_col='phq9_cat_delta', top_n=20):
    """
    Calcula la correlación de Spearman de todas las features contra el target
    y muestra las Top N más fuertes (positivas y negativas).
    """
    # Seleccionar solo columnas numéricas
    numeric_df = df.select_dtypes(include=[np.number])
    
    # Calcular correlación solo contra el target (más rápido que matriz completa)
    correlations = numeric_df.corrwith(numeric_df[target_col], method='spearman')
    
    # Eliminar el target mismo y columnas obvias
    correlations = correlations.drop([target_col, 'phq9_cat_end', 'phq9_cat_start', 'target_binary_risk'], errors='ignore')
    
    # Ordenar por valor absoluto (Series.sort_values no necesita 'by')
    correlations_abs = correlations.abs()
    top_corr = correlations_abs.sort_values(ascending=False).head(top_n)
    
    # Preparar datos para plot (usar los índices de top_corr para obtener valores originales)
    plot_data = correlations.loc[top_corr.index]
    
    # Colores: Rojo si correlación positiva (aumenta target), Azul si negativa (disminuye target)
    colors = ['#e74c3c' if x > 0 else '#3498db' for x in plot_data.values]
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x=plot_data.values, y=plot_data.index, palette=colors)
    
    plt.title(f"Top {top_n} Features Correlacionadas con '{target_col}' (Spearman)", fontsize=14)
    plt.xlabel("Coeficiente de Correlación")
    plt.axvline(0, color='black', linewidth=0.8)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.show()
    
    return plot_data

def analizar_hipotesis_slope_vs_mean(df, target_col='phq9_cat_delta'):
    """
    Compara sistemáticamente si la versión '_slope' de una variable 
    correlaciona mejor que la versión '_mean'.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corrs = numeric_df.corrwith(numeric_df[target_col], method='spearman').abs()
    
    # Buscar pares de features
    slope_cols = [c for c in df.columns if '_slope' in c]
    
    comparacion = []
    
    for slope_feat in slope_cols:
        # Intentar reconstruir el nombre de la feature base
        # Asumiendo formato: nombre_base_slope
        base_name = slope_feat.replace('_slope', '')
        mean_feat = f"{base_name}_mean"
        
        if mean_feat in df.columns:
            corr_slope = corrs.get(slope_feat, 0)
            corr_mean = corrs.get(mean_feat, 0)
            
            ganador = 'Slope' if corr_slope > corr_mean else 'Mean'
            diff = corr_slope - corr_mean
            
            comparacion.append({
                'Feature Base': base_name,
                'Corr Slope': corr_slope,
                'Corr Mean': corr_mean,
                'Ganador': ganador,
                'Diferencia': diff
            })
            
    df_comp = pd.DataFrame(comparacion)
    
    # Resumen
    if not df_comp.empty:
        wins_slope = len(df_comp[df_comp['Ganador'] == 'Slope'])
        wins_mean = len(df_comp[df_comp['Ganador'] == 'Mean'])
        print(f"--- RESUMEN DEL TORNEO: SLOPE vs MEAN ---")
        print(f"Variables donde gana SLOPE (Tendencia): {wins_slope}")
        print(f"Variables donde gana MEAN (Promedio): {wins_mean}")
        
        # Plot de dispersión de la comparación
        plt.figure(figsize=(8, 8))
        sns.scatterplot(data=df_comp, x='Corr Mean', y='Corr Slope', hue='Ganador', palette={'Slope': 'red', 'Mean': 'blue'})
        plt.plot([0, 0.5], [0, 0.5], 'k--', alpha=0.5) # Línea de identidad
        plt.title("Torneo de Correlación: Tendencia (Slope) vs Nivel (Mean)")
        plt.xlim(0, max(df_comp['Corr Mean'].max(), df_comp['Corr Slope'].max()) + 0.05)
        plt.ylim(0, max(df_comp['Corr Mean'].max(), df_comp['Corr Slope'].max()) + 0.05)
        plt.show()
        
    return df_comp


from sklearn.preprocessing import MinMaxScaler

# ==========================================
# DIMENSIÓN 3: PERFILAMIENTO CLÍNICO
# ==========================================

def plot_perfil_radar_riesgo(df, top_features, title="Perfil Clínico: Pacientes que Mejoran vs Empeoran"):
    """
    Genera un gráfico de Radar comparando el promedio de las features normalizadas
    entre los pacientes que EMPEORARON (Risk=1) y los que NO (Risk=0).
    """
    # 1. Seleccionar datos y normalizar (Escala 0-1 para que el radar sea legible)
    # Usamos las features del top ranking + el target binario
    # Si es una Series, extraer el índice; si es una lista, usarla directamente
    if isinstance(top_features, pd.Series):
        cols_to_plot = list(top_features.index)
    elif isinstance(top_features, list):
        cols_to_plot = top_features
    else:
        cols_to_plot = list(top_features)
    
    # Filtrar solo las que existen en el df
    cols_validas = [c for c in cols_to_plot if c in df.columns]
    
    if not cols_validas:
        print("No se encontraron features válidas para el Radar.")
        return

    df_subset = df[cols_validas + ['target_binary_risk']].copy()
    
    # Escalar min-max solo para visualización
    scaler = MinMaxScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df_subset[cols_validas]), columns=cols_validas)
    df_scaled['target_binary_risk'] = df_subset['target_binary_risk'].values
    
    # 2. Calcular promedios por grupo
    # Grupo 0: Control (Mejoró/Igual)
    # Grupo 1: Riesgo (Empeoró)
    means = df_scaled.groupby('target_binary_risk').mean()
    
    categories = list(means.columns)
    
    fig = go.Figure()

    # Trazo para Grupo RIESGO (Empeoró) - Rojo
    fig.add_trace(go.Scatterpolar(
          r=means.loc[1].values,
          theta=categories,
          fill='toself',
          name='Empeoró (Alerta)',
          line_color='red',
          opacity=0.6
    ))
    
    # Trazo para Grupo CONTROL (Mejoró/Igual) - Azul/Verde
    fig.add_trace(go.Scatterpolar(
          r=means.loc[0].values,
          theta=categories,
          fill='toself',
          name='Mejoró/Igual',
          line_color='#2ecc71',
          opacity=0.5
    ))

    fig.update_layout(
      polar=dict(
        radialaxis=dict(
          visible=True,
          range=[0, 1] # Como normalizamos, va de 0 a 1
        )),
      title=title,
      showlegend=True
    )

    fig.show()

def plot_boxplots_top_features(df, top_features_names, target_col='phq9_change_direction'):
    """
    Muestra boxplots de las 6 features más importantes, separadas por dirección del cambio.
    Permite ver si la mediana se desplaza visiblemente entre grupos.
    """
    # Tomamos las primeras 6 features para no saturar
    features_to_plot = top_features_names[:6]
    
    plt.figure(figsize=(15, 10))
    
    for i, feature in enumerate(features_to_plot):
        if feature not in df.columns: continue
            
        plt.subplot(2, 3, i+1)
        
        # Orden: Mejoró -> Igual -> Empeoró
        sns.boxplot(x=target_col, y=feature, data=df, 
                    order=['Mejoró', 'Igual', 'Empeoró'],
                    palette={'Mejoró': '#2ecc71', 'Igual': '#95a5a6', 'Empeoró': '#e74c3c'})
        
        plt.title(f"Distribución de: {feature}", fontsize=10)
        plt.xlabel("")
        plt.grid(axis='y', alpha=0.3)
        
    plt.tight_layout()
    plt.show()



# ==========================================
# DIMENSIÓN 4: REDUNDANCIA Y CLUSTERING
# ==========================================
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform


def plot_dendrograma_features(df, method='spearman', metric='ward'):
    """
    Agrupa las features basándose en qué tan similar es su comportamiento.
    Ayuda a identificar bloques de información repetida.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame con las features a analizar
    method : str, default='spearman'
        Método de correlación: 'pearson', 'spearman', o 'kendall'
    metric : str, default='ward'
        Método de linkage para el dendrograma: 'ward', 'complete', 'average', etc.
    """
    # 1. Seleccionar solo numéricas y quitar targets
    cols_drop = ['id_participant', 'month', 'quarter', 
                 'phq9_cat_start', 'phq9_cat_end', 'phq9_score_start', 'phq9_score_end', 
                 'phq9_cat_delta', 'phq9_change_direction', 'target_binary_risk']
    
    # Filtrar columnas que existen en el df
    cols_drop = [c for c in cols_drop if c in df.columns]
    df_feat = df.drop(columns=cols_drop).select_dtypes(include=[np.number])
    
    # 2. Calcular Matriz de Correlación
    # Spearman es mejor para detectar relaciones monótonas no lineales
    corr_matrix = df_feat.corr(method=method)
    
    # Manejo de NaNs en la correlación (si una feature es constante, da NaN)
    corr_matrix = corr_matrix.fillna(0)
    
    # 3. Clustering Jerárquico
    # Convertimos correlación a distancia (1 - |corr|)
    # Si corr es 1 (idénticos), distancia es 0.
    distance_matrix = 1 - corr_matrix.abs()
    
    # Para hierarchy.linkage, necesitamos la forma condensada o cuadrada
    # A veces hay errores de punto flotante generando distancias negativas minúsculas, corregimos:
    distance_matrix = distance_matrix.clip(lower=0)
    condensed_dist = squareform(distance_matrix)
    
    Z = hierarchy.linkage(condensed_dist, method=metric)
    
    # 4. Plot
    plt.figure(figsize=(12, 6))
    plt.title(f"Dendrograma de Redundancia de Features (Correlación: {method}, Linkage: {metric})", fontsize=14)
    plt.xlabel("Índice de Features")
    plt.ylabel("Distancia (1 - Correlación)")
    
    # Dendrograma
    # color_threshold=0.3 significa: corta clusters si la correlación es > 0.7 (dist < 0.3)
    dn = hierarchy.dendrogram(Z, no_labels=True, color_threshold=0.3)
    
    plt.axhline(y=0.3, c='r', ls='--', alpha=0.5, label='Umbral de Redundancia (corr > 0.7)')
    plt.legend()
    plt.show()
    
    return corr_matrix, Z

def listar_features_redundantes(corr_matrix, threshold=0.90):
    """
    Devuelve pares de variables con correlación absoluta mayor al threshold.
    """
    # Usamos la matriz triangular superior para no repetir pares
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    # Buscar colinealidad
    redundantes = []
    
    for column in upper.columns:
        # Qué filas (índice) tienen alta correlación con esta columna
        feat_correlacionadas = upper.index[upper[column].abs() > threshold].tolist()
        
        for feat in feat_correlacionadas:
            val = upper.loc[feat, column]
            redundantes.append({
                'Feature A': feat,
                'Feature B': column,
                'Correlación': val
            })
            
    df_red = pd.DataFrame(redundantes)
    if not df_red.empty:
        df_red = df_red.sort_values('Correlación', ascending=False)
        
    return df_red