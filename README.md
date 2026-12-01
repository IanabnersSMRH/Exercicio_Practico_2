# Exercicio Practico 2
# Segmentación de Clientes con Aprendizaje No Supervisado en AWS EC2 y S3

Pipeline de aprendizaje automático no supervisado desplegado en una instancia **Ubuntu en AWS EC2**, enfocado en la segmentación multivariada de clientes de comercio electrónico. El flujo abarca la estandarización de variables con `StandardScaler`, la selección del número óptimo de clústeres ($K$) mediante métricas de validación interna, la reducción de dimensionalidad a 2D con **PCA**, y la serialización y carga de los artefactos entrenados (`.pkl`) hacia un bucket de **Amazon S3**.

---

## Estructura del Proyecto

* `practica_segmentacion_ec2.py`: Script principal con el entrenamiento, evaluación de métricas, serialización de artefactos y subida automática a S3.
* `modelo_kmeans_clientes.pkl`: Modelo final de clustering K-Means entrenado con $K = 4$.
* `scaler_clientes.pkl`: Escalador `StandardScaler` ajustado a las 6 variables de entrada.
* `pca_clientes.pkl`: Modelo PCA entrenado para proyección en 2 componentes principales.
* `requirements.txt` / `.gitignore`: Dependencias del proyecto y exclusión del entorno virtual (`venv/`).

---

## Conclusiones

* **Selección de $K = 4$:** En las pruebas de $K \in [2, 5]$, $K = 4$ obtuvo el mayor Coeficiente de Silueta (`0.6863`) y el menor Índice Davies-Bouldin (`0.4625`) —además del mayor Índice Calinski-Harabasz (`4846.2292`)—, lo que indica clústeres bien compactos y separados acordes a los 4 centros simulados.
* **Compresión con PCA a 2D:** Al reducir de 6 a 2 dimensiones, PCA conservó el `87.63%` de la varianza total explicada, reteniendo la mayor parte de la estructura de los datos para visualización en 2D con una pérdida baja de información (`12.37%`).
* **Integración de los `.pkl` en producción:** En una API REST o servicio conectado a AWS S3, se descargan y cargan en memoria con `joblib.load()` al iniciar: primero se aplica `scaler_clientes.pkl` (`transform`) a los datos entrantes, luego `modelo_kmeans_clientes.pkl` (`predict`) para asignar el segmento y finalmente `pca_clientes.pkl` (`transform`) si se requieren coordenadas 2D.

---

## Resultados obtenidos

* **Mejores hiperparámetros (`GridSearchCV`, 5-Fold):** `criterion='entropy'`, `max_depth=8`, `n_estimators=100`
* **Matriz de confusión:** `[[173, 6], [6, 15]]`
* **Clase `Fraude (1)`:** `precision: 0.71`, `recall: 0.71`, `f1-score: 0.71` (soporte: 21)
* **Clase `Normal (0)`:** `precision: 0.97`, `recall: 0.97`, `f1-score: 0.97` (soporte: 179)
* **Accuracy general:** `0.94`
* **ROC-AUC Score:** `0.8319`

---

### Comentarios personales

* **Recall de la clase `Fraude (1)` (`0.71`):** En el conjunto de prueba de 200 transacciones, el modelo detectó 15 de los 21 fraudes reales y dejó pasar 6 (además de registrar 6 falsos positivos en transacciones normales). Aunque `class_weight='balanced'` ayuda a compensar el desbalance, en un escenario bancario real conviene analizar si se ajusta el umbral de clasificación para reducir aún más los fraudes no detectados.
* **ROC-AUC Score (`0.8319`):** Indica una buena capacidad de discriminación entre operaciones normales y fraudulentas a través de distintos umbrales, con un rendimiento sólido para este dataset simulado y margen para seguir iterando con más datos o ingeniería de características.

---

## Requisitos e Instalación

```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn joblib boto3
python3 practica_segmentacion_ec2.py

