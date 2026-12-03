# Evaluación de riesgo crediticio

Proyecto LI22 de Machine Learning **Rafaela Marta**. 
Implementa un árbol de decisión, Gaussian Mixture Models (GMM) y un entorno simulado con Deep Q-Network (DQN).

## Dataset

- Fuente de Kaggle: [Default of Credit Card Clients](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)
- Fuente de documentación y descarga: [UCI Machine Learning Repository, ID 350](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients%2Bdataset)
- El archivo original tiene 30.000 filas y 25 columnas en CSV: ID, 23 predictores y el objetivo `default.payment.next.month`.
- Para mantener pequeño el proyecto se usa una muestra estratificada determinista de 5.000 filas. Conserva el 22,12 % de incumplimiento y pesa aproximadamente 478 KB.
- Predictores del origen: 3 categóricos (SEX, EDUCATION, MARRIAGE) y 20 numéricos. El ID no entra en los modelos.
- El origen no contiene ingresos ni endeudamiento total; límite de crédito, facturas y pagos son proxies. Consulta `docs/diccionario_datos.md`.
- La ficha de UCI declara licencia CC BY 4.0. Mantener la atribución de la fuente al reutilizar los datos.

La guía de la práctica pide reservar el dataset con el docente. El conjunto no coincide con los datasets excluidos que compartió Rafaela; confirma igualmente la reserva por el canal de clase antes de entregar.

## Estructura

```text
repositorio-TI26-Marta/
├── README.md
├── data/
│   ├── raw/                   # CSV original y archivo ZIP descargado
│   └── processed/             # muestra estratificada de 5.000 filas
├── docs/
│   ├── informe_final.docx
│   ├── presentacion.pdf
│   └── diccionario_datos.md
├── figures/                   # gráficas del informe y de los notebooks
├── notebooks/                 # seis etapas indicadas por la guía
├── results/                   # métricas y auditorías generadas
├── src/                       # análisis reproducible y constructores
└── requirements.txt
```

## Cómo reproducir

### Resultados y muestra con Node.js

Requiere Node.js 18 o posterior; no necesita paquetes npm.

```powershell
node src/analysis.mjs
```

Lee `data/raw/UCI_Credit_Card.csv`, recrea la muestra con semilla fija `20261206` y escribe `data/processed/credit_default_5000.csv` y `results/analysis_results.json`.

### Notebooks Python

Con Python 3.10 o posterior, desde la raíz del repositorio:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab
```

Ejecuta en orden `01_EDA.ipynb` a `06_model_comparison.ipynb`. Los notebooks vuelven a generar los gráficos y resultados de cada enfoque. La implementación de scikit-learn/NumPy puede dar pequeñas diferencias frente al script Node por el generador aleatorio y los optimizadores.

### Google Colab

Abre `notebooks/Colab_riesgo_crediticio.ipynb`, pulsa **Entorno de ejecución → Ejecutar todo** y sube el CSV o ZIP cuando se solicite.

### Reconstruir el Word

```powershell
node src/analysis.mjs
node src/build_report.mjs
node src/build_presentation.mjs
```

## Resultados principales del análisis ejecutado

- División estratificada: 4.000 train y 1.000 test.
- Árbol: entropía, profundidad 3; accuracy 0,813, F1 0,452 y ROC-AUC 0,724. El recall 0,348 implica que muchos incumplimientos no se detectan con umbral 0,5.
- GMM: se probaron 2 a 6 componentes; el menor BIC estuvo en K=6, justo en el límite explorado, por lo que el número de perfiles queda abierto.
- DQN: 1.200 episodios de 32 solicitudes; retorno de prueba medio 0,953 por solicitud, frente a −0,073 con acciones aleatorias. La recompensa es una simulación académica, no una rentabilidad real.

## Referencias y responsabilidad

La guía requiere tres referencias de libros en APA; están incluidas en el informe. El dataset representa titulares de tarjeta de Taiwán en 2005 y no debe usarse para decidir créditos reales. El modelo supervisado incluye variables demográficas; una aplicación real requeriría revisión jurídica, análisis de equidad, datos actuales y supervisión humana.
