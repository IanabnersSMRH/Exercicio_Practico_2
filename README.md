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

## Cconclusiones

* Por qué $K = 4$ es el valor óptimo según Coeficiente de Silueta (0.6863) e Índice Davies-Bouldin (0.4625) (y si quieres, también Calinski-Harabasz 4846.2292).
* Cuánta información retuvo PCA al comprimir de 6 a 2 dimensiones (87.63% de varianza explicada).
* Cómo se integran los tres archivos .pkl al consumir el modelo en producción (por ejemplo, desde una API REST o un bucket de AWS S3).

---

## Requisitos e Instalación

```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn joblib boto3
python3 practica_segmentacion_ec2.py```

---
