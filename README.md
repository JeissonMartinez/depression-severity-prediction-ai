# Depression Severity Prediction AI Models

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-Academic-green.svg)
![Status](https://img.shields.io/badge/Status-Research--In--Progress-orange.svg)
![Framework](https://img.shields.io/badge/Framework-Scikit--Learn%20%7C%20LightGBM%20%7C%20XGBoost-blueviolet)

Este repositorio contiene el ecosistema de Inteligencia Artificial desarrollado para la predicción de la severidad de la depresión, integrando biomarcadores digitales y datos clínicos.

**Institución:** Laboratorio de Tecnologías Interactivas & Experiencia de Usuario (LITUX) - Universidad Autónoma de Zacatecas (UAZ).  
**Marco Académico:** Prácticas Profesionales del Máster Universitario en Inteligencia Artificial (UNIR).  
**Autores:** Ing. Jeisson Martínez Flórez, Dr. Huitzy Luna, Dr. Alexander Morgan.

---

## 📝 Descripción del Proyecto

La depresión es un reto de salud pública que requiere herramientas de diagnóstico más objetivas. Este proyecto desarrolla un **sistema multimodal de eSalud** que combina:
1.  **Datos Subjetivos:** Escalas psicométricas PHQ-9 (Patient Health Questionnaire).
2.  **Datos Objetivos:** Actividad física y métricas de sueño recolectadas mediante sensores *wearables* (Dataset DiSCover / PSYCHE-D).

El enfoque principal es la **clasificación de riesgo**, detectando si un paciente experimentará un aumento en su categoría de severidad (empeoramiento) basándose en las tendencias de comportamiento del trimestre anterior.

---

## 🧪 Metodología Científica

El flujo de trabajo se ha diseñado bajo un estándar de experimentación riguroso:

### 1. Ingeniería de Características Multimodal
* **Agregación Trimestral:** Los datos se procesan en bloques de 3 meses.
* **Cálculo de Pendientes (Slopes):** Mediante regresión lineal (`scipy.stats.linregress`), se extrae la tendencia (incremento/decremento) de la actividad física para capturar la dinámica temporal del paciente.
* **Imputación en Dos Niveles:**
    * **Nivel 1:** Imputación intra-sujeto basada en la consistencia histórica.
    * **Nivel 2:** Imputación multivariada avanzada (MICE) para completar vacíos persistentes mediante correlaciones entre participantes.

### 2. Pipeline de Selección de Características ("The Competition")
Se implementó un sistema de competencia entre **12 selectores de características** para identificar los predictores más robustos:
* **Basados en Filtros:** Correlación, Información Mutua (SelectKBest).
* **Basados en Wrappers/Embebidos:** RFE (Recursive Feature Elimination), Lasso CV, Boruta (Shadow Features).
* **Heurísticos:** Algoritmos Genéticos para optimización de subconjuntos de variables.

### 3. Estrategia de Validación: "El Doble Juez"
Para evitar el sobreajuste y garantizar la generalización, cada subconjunto de características es evaluado por dos modelos independientes:
1.  **Juez Lineal:** Logistic Regression (evalúa separabilidad lineal).
2.  **Juez No Lineal:** Random Forest (evalúa interacciones complejas).

---

## 📊 Resultados y Métricas Clave [En progreso]

* **Objetivo de Rendimiento:** Superar el baseline de **0.44 en Quadratic Weighted Kappa (QWK)** y **0.38 en AUPRC**.
* **Métricas de Evaluación:** Se reportan MCC (Matthews Correlation Coefficient), Balanced Accuracy y F1-Score para manejar el desbalance de clases.
* **Hallazgos:** Los biomarcadores de sueño y la variabilidad de la actividad motriz han demostrado ser los predictores más estables frente al ruido de los sensores.

---

## 📂 Estructura del Repositorio

```text
├── data/                   # Datasets (Raw, Processed, Final)
├── notebooks/              # Flujo experimental paso a paso
│   ├── 01_Dataset.ipynb    # EDA y Preprocesamiento
│   └── 02_Selectores.ipynb # Competencia de algoritmos de selección
├── src/                    # Scripts de utilidad (Core Logic)
│   ├── utils_agg.py        # Motor de agregación y slopes
│   ├── utils_selectors.py  # Pipeline de competencia de features
│   └── utils_eda.py        # Generación de variables target y visualización
├── models/                 # Modelos entrenados (.joblib)
└── requirements.txt        # Dependencias del entorno
```

---

## 🛠️ Instalación y Requisitos
El proyecto está optimizado para ejecutarse en entornos Conda (MacBook Pro M1/M2 y Windows).

```bash
# Crear y activar entorno
conda create -n depression_ai python=3.10
conda activate depression_ai

# Instalar dependencias
pip install -r requirements.txt
```

---

## 📚 Librerías principales:

`scikit-learn & scipy`: Modelado y estadística.

`boruta & sklearn-genetic`: Selección avanzada de características.

`lightgbm & xgboost`: Algoritmos de gradiente boosting.

`plotly & seaborn`: Visualización científica.

---

## 🤝 Créditos y Agradecimientos

Este proyecto es una colaboración entre el Laboratorio LITUX (UAZ) y la UNIR. Agradecemos al equipo del proyecto DiSCover por facilitar el acceso a los datos de investigación clínica.

© 2026 - Jeisson Martínez Flórez | UAZ - UNIR
