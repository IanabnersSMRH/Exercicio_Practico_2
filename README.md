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



---

## Instalación y ejecución

1. Clonar el repositorio y entrar a la carpeta del proyecto:
   ```bash
   git clone [https://github.com/IanabnersSMRH/Exercicio_Practico_2.git](https://github.com/IanabnersSMRH/Exercicio_Practico_2.git)
   cd Exercicio_Practico_2
   ```

2. Crear y activar el entorno virtual e instalar dependencias:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. Configurar las credenciales de AWS y el nombre de tu bucket en el entorno antes de ejecutar (sin dejar valores reales hardcodeados en el código al subir a Git):
   ```bash
   export AWS_ACCESS_KEY_ID="TU_ACCESS_KEY"
   export AWS_SECRET_ACCESS_KEY="TU_SECRET_KEY"
   export AWS_SESSION_TOKEN="TU_SESSION_TOKEN"
   export AWS_DEFAULT_REGION="us-east-1"
   export S3_BUCKET_NAME="nombre-de-tu-bucket"
   ```

4. Ejecutar el pipeline para entrenar, evaluar, serializar los archivos `.pkl` y subirlos a S3:
   ```bash
   python3 practica_segmentacion_ec2.py
   ```
