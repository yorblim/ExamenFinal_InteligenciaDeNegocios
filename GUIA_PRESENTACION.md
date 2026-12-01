# Guía de presentación – Estacionamiento Inteligente

**Curso:** Inteligencia de Negocios – Examen final
**Equipo:** Oscar Ailthoon Espinoza Nieto · Jorcaef Vicente Rivera Cusihuaman · Iarley Josue Ramirez Lligua · Wilder Ronald Ccasani Quispe
**Repositorio:** https://github.com/yorblim/ExamenFinal_InteligenciaDeNegocios

> ⏰ Hora máxima de ingreso: **15:50**. Se descuenta 1 punto por cada bloque completo de 5 minutos de tardanza.

---

## Índice
1. [Fase 1 – Planificación en aula (para copiar en papel)](#1-fase-1--planificación-en-aula)
2. [Antes de la revisión: preparar la laptop](#2-antes-de-la-revisión-preparar-la-laptop)
3. [Demostración paso a paso (quién dice qué)](#3-demostración-paso-a-paso)
4. [Cómo funciona el código (para explicar las decisiones)](#4-cómo-funciona-el-código)
5. [Resultados e interpretación](#5-resultados-e-interpretación)
6. [Preguntas probables del docente](#6-preguntas-probables-del-docente)
7. [Si algo falla durante la demo](#7-si-algo-falla-durante-la-demo)
8. [Checklist final](#8-checklist-final)

---

## 1. Fase 1 – Planificación en aula

No hace falta laptop: copien esto en papel o en el celular.

**1. Problema y propósito.** Los estacionamientos controlan la ocupación a mano o con sensores costosos por plaza, y no saben qué tipo de vehículo ocupa cada espacio. Con una foto cenital del estacionamiento (4 filas × 8 plazas) identificamos el tipo de vehículo de cada plaza para **asignar espacios según el tamaño, cobrar la tarifa correcta y medir la ocupación**.

**2. Cuatro clases.** Se diferencian por la forma, no por el color:

| Clase | Rasgo de forma |
|---|---|
| `carro` | Rectángulo mediano con parabrisas, techo y luneta |
| `moto` | Delgada y alargada, dos ruedas en línea y manubrio |
| `camioneta` | La más grande, con cabina y caja de carga con líneas |
| `cuatrimoto` | Pequeña, con 4 ruedas anchas a la vista y manubrio |

La plaza vacía **no es una clase**: la detecta OpenCV antes, solo para calcular la ocupación.

**3. Obtención de imágenes.** Modalidad B, generador propio: una página HTML + JavaScript (`parking-generator/index.html`) que dibuja el estacionamiento y exporta un JSON con la clase de cada plaza. Fotografiamos la pantalla con el celular.

**4. Plan de imágenes.** 6 fotos con distribuciones distintas: **4 para entrenamiento y 2 para prueba**, separadas por foto completa. Cada foto se recorta en 32 plazas y cada vehículo se guarda como imagen individual en `dataset/train/<clase>` o `dataset/test/<clase>`.

**5. Resultado esperado.** Un modelo HOG + SVM que clasifique cada vehículo, con accuracy y matriz de confusión, más un inventario por foto (cuántos de cada tipo, dónde están y cuántas plazas libres) que se consulta desde la terminal de VS Code.

**Tareas:**

| Integrante | Responsabilidad | En la demo presenta |
|---|---|---|
| Oscar Ailthoon Espinoza Nieto | Generador, fotos y repositorio | Problema, clases y generador |
| Jorcaef Vicente Rivera Cusihuaman | Procesamiento OpenCV (comun.py y preparar_dataset.py) | Esquinas, recortes y dataset |
| Iarley Josue Ramirez Lligua | Entrenamiento y evaluación | HOG + SVM, accuracy y matriz |
| Wilder Ronald Ccasani Quispe | Predicción, consola e interpretación | Predicción, consola y limitaciones |

---

## 2. Antes de la revisión: preparar la laptop

1. Abrir VS Code → **Archivo → Abrir carpeta…** → `Estacionamiento Inteligente\Estacionamiento Inteligente`. A la izquierda deben verse `comun.py` y `README.md`.
2. Abrir la terminal: **Terminal → Nuevo terminal**.
3. **Solo si es otra PC** (por ejemplo, la del laboratorio): descargar el proyecto.
   ```powershell
   git clone https://github.com/yorblim/ExamenFinal_InteligenciaDeNegocios.git
   ```
   Abrir la carpeta descargada en VS Code, crear el entorno:
   ```powershell
   python -m venv .venv
   ```
   E instalar las librerías:
   ```powershell
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
4. Hacer **una pasada completa de prueba** con los comandos de la sección 3 antes de que llegue el docente.
5. Dejar abiertos en pestañas: `README.md`, `resultados/matriz_confusion.png`, `resultados/anotadas/captura_004_anotada.jpg` y una foto de `capturas/evaluacion/`.

---

## 3. Demostración paso a paso

Unos 6–8 minutos en total. Cada comando se copia en la terminal y se pulsa Enter.

### Paso 1 – Problema, clases y generador · Oscar (1 min)
- Explicar el problema y las 4 clases (sección 1).
- Abrir `parking-generator/index.html` en el navegador (clic derecho → *Revelar en el Explorador de archivos* → doble clic). Cambiar algunas plazas y pulsar *Nueva apariencia*.
- Abrir una foto de `capturas/entrenamiento/` y su `.json`.

> **Qué decir:** "El generador cambia la posición, la orientación y el color de cada vehículo. Las clases se distinguen por la forma, y la imagen no muestra el nombre de la clase, solo el código de la plaza. Tomamos 6 fotos de la pantalla con el celular, y cada una tiene un JSON con la clase real de cada plaza."

### Paso 2 – Preparar el dataset · Jorcaef (1–2 min)
```powershell
.venv\Scripts\python preparar_dataset.py
```
Muestra las fotos procesadas, la **tabla de imágenes por clase** y el **umbral de plaza vacía**.

Después, abrir en el explorador `dataset/train/moto/` y `dataset/test/cuatrimoto/` para que se vean las imágenes individuales.

> **Qué decir:** "OpenCV lee y valida cada foto y detecta solo las 4 esquinas de la cuadrícula usando las líneas blancas. Luego corrige la perspectiva y recorta las 32 plazas. Cada vehículo se guarda en la carpeta de su clase, y el nombre de la carpeta es la etiqueta. Usamos 4 fotos para entrenamiento y 2 para prueba, separadas por foto, así que ninguna imagen de prueba sale de una foto de entrenamiento. Tenemos 101 imágenes de entrenamiento y 52 de prueba, más que el mínimo de 4 y 2 por clase."

### Paso 3 – Entrenar · Iarley (1 min)
```powershell
.venv\Scripts\python entrenar_modelo.py
```
Muestra 101 imágenes, 1764 características HOG por imagen y la validación cruzada.

> **Qué decir:** "Cada imagen se pasa a gris, se lleva a 64×64 y se ecualiza. HOG la convierte en 1764 números que describen la silueta a partir de los bordes. Con eso entrenamos un SVM con kernel RBF. La validación cruzada se agrupa por foto, para que una misma foto no quede repartida entre entrenamiento y validación. El modelo se guarda en `modelo/modelo_hog_svm.joblib`."

### Paso 4 – Evaluar con las imágenes de prueba · Iarley (1 min)
```powershell
.venv\Scripts\python evaluar_modelo.py
```
Muestra accuracy, precisión, recall y F1 por clase y la matriz de confusión. Abrir `resultados/matriz_confusion.png`.

> **Qué decir:** "Con las 52 imágenes de prueba, que el modelo nunca vio, el accuracy fue 1.000: la matriz de confusión no tiene errores fuera de la diagonal."

### Paso 5 – Predecir imágenes individuales · Wilder (1 min)
```powershell
.venv\Scripts\python predecir_imagen.py dataset\test\moto\captura_004_A1.png
```
```powershell
.venv\Scripts\python predecir_imagen.py dataset\test\cuatrimoto
```
Muestra la clase predicha, la **confianza** (diferencia entre los dos puntajes más altos del SVM) y si coincide con la carpeta real.

### Paso 5b – Plazas vacías · Jorcaef (1 min)
```powershell
.venv\Scripts\python evaluar_libres.py
```
Muestra el accuracy de libre/ocupada, la matriz 2×2, los errores y las plazas más cercanas al umbral. Abrir `resultados/matriz_libres_test.png` y la carpeta `plazas_vacias/test/`.

> **Qué decir:** "La plaza vacía no es una de las 4 clases, así que no entra al SVM. La decide antes una regla de OpenCV: si la plaza tiene pocos bordes Canny, está libre. En las fotos de prueba acertó 12 de 12 libres y 52 de 52 ocupadas. Las más cercanas al umbral son las plazas con mancha de aceite (D5 y D6 de la foto 004). En entrenamiento hubo un error: una moto oscura (A8 de la foto 002) se tomó como libre."

### Paso 6 – Predecir el estacionamiento completo · Wilder (1 min)
```powershell
.venv\Scripts\python predecir_estacionamiento.py
```
Abrir `resultados/anotadas/captura_004_anotada.jpg`: cada plaza aparece con un recuadro y la clase predicha.

> **Qué decir:** "Para cada plaza, primero OpenCV decide si está vacía mirando la cantidad de bordes. Si no está vacía, el SVM decide entre las 4 clases. El JSON real se lee solo después de predecir, para comparar. Las dos fotos de prueba salieron 32 de 32."

### Paso 7 – Consola de consulta · Wilder (1 min)
```powershell
.venv\Scripts\python consulta.py
```
Dentro de la consola:
```text
resumen captura_004
contar captura_004 moto
donde captura_004 camioneta
libres captura_004
mapa captura_004
comparar
salir
```

> **Qué decir:** "Esta es la información de negocio: ocupación, cuántos vehículos hay de cada tipo y en qué plaza, y cuáles están libres, por ejemplo para cobrar la tarifa o asignar espacios."

### Paso 8 – Interpretación y limitaciones · Todos (1 min)
Ver la sección 5.

---

## 4. Cómo funciona el código

| Archivo | Para qué sirve |
|---|---|
| `comun.py` | Funciones compartidas: lectura, validación, esquinas, perspectiva, recortes, HOG y plaza vacía |
| `preparar_dataset.py` | Arma `dataset/train` y `dataset/test` y calcula el umbral de plaza vacía |
| `entrenar_modelo.py` | Entrena HOG + SVM y guarda el modelo |
| `evaluar_modelo.py` | Accuracy, reporte y matriz de confusión con `dataset/test` |
| `evaluar_libres.py` | Accuracy y matriz 2×2 de la regla de plaza vacía (libre/ocupada) |
| `predecir_imagen.py` | Clasifica imágenes individuales |
| `predecir_estacionamiento.py` | Clasifica las 32 plazas de una foto y genera el inventario |
| `consulta.py` | Consola para consultar el inventario |

### Las decisiones, en orden

1. **Leer y validar** (`leer_imagen`, `validar_etiquetas`): si una imagen está dañada o el JSON no tiene 4×8 plazas con clases válidas, se avisa y no se usa.
2. **Detectar esquinas** (`detectar_esquinas`):
   - Pasa la foto a HSV y se queda con los píxeles blancos (poca saturación y mucho brillo).
   - Una apertura morfológica con un kernel vertical deja solo las líneas largas que separan las plazas y borra los textos y los vehículos.
   - Los extremos de la línea más a la izquierda y de la más a la derecha dan las 4 esquinas.
   - Si falla, se pueden marcar con clics (`--manual`).
3. **Corregir la perspectiva** (`getPerspectiveTransform` + `warpPerspective`): la foto está inclinada. Al enderezarla, cada plaza queda en la misma posición y se recorta por coordenadas.
4. **Recortar** las 32 plazas, de 120×120 cada una.
5. **Preprocesar** (`preparar`):
   - **Escala de grises:** el color es aleatorio y no debe influir.
   - **64×64:** HOG necesita un tamaño fijo.
   - **`equalizeHist`:** compensa la diferencia de brillo entre fotos.
6. **HOG** (`cv2.HOGDescriptor`, ventana 64×64, celdas de 8×8, 9 orientaciones): calcula 1764 valores que describen las orientaciones de los bordes, es decir, la silueta.
7. **SVM** (`StandardScaler` + `SVC` con kernel RBF, C=10):
   - Funciona bien con pocos datos y muchas características.
   - El kernel RBF separa clases que no son linealmente separables.
   - `StandardScaler` pone todas las características en la misma escala.
8. **Plaza vacía** (`densidad_bordes`):
   - Cuenta la proporción de bordes Canny en el centro de la plaza.
   - Los umbrales de Canny se ajustan al brillo de cada foto (0.5× y 1.2× la mediana).
   - El umbral que separa vacía de ocupada **se calcula con las fotos de entrenamiento** (0.030), no se inventa.

### Modificaciones respecto al proyecto de la tienda (`cv-lab`)

La rúbrica (criterio 4) pide explicar **las modificaciones realizadas**. Esto es lo que cambiamos respecto a los archivos de referencia que nombra la guía (sección 4.4):

| Referencia | Qué cambiamos y por qué |
|---|---|
| `cv-lab/preparar_dataset.py` (cuadrícula 4×8 de un anaquel) | Nuestro `preparar_dataset.py` sigue partiendo de una foto 4×8, pero ahora **guarda cada vehículo como imagen individual** en `dataset/train/<clase>/` o `dataset/test/<clase>/`, como pide la guía. Además: 1) **detecta solo las esquinas** de la cuadrícula con las líneas blancas (`detectar_esquinas`); 2) **no guarda las plazas vacías**, porque no son una de las 4 clases; 3) renombra `auto` a `carro`; 4) calcula el umbral de plaza vacía con las fotos de entrenamiento. |
| `cv-lab/entrenar_modelo.py` | Clases nuevas (`carro`, `moto`, `camioneta`, `cuatrimoto`). Las imágenes se leen desde las carpetas, y **el nombre de la carpeta es la etiqueta**. Train y test se **separan por foto completa** (4 y 2). La validación cruzada usa `GroupKFold` por foto, para que las plazas de una misma foto no queden a los dos lados. Se agregó `equalizeHist` por las diferencias de luz de las fotos con celular. |
| `cv-lab/predecir_anaqueles.py` | Ahora hay dos programas: **`predecir_imagen.py`**, que recibe **imágenes individuales** como pide la guía, y `predecir_estacionamiento.py`, que aplica el modelo a una foto completa para el inventario de ocupación. |
| Nuevo | `evaluar_modelo.py` (accuracy, reporte y matriz de confusión sobre `dataset/test`) y `consulta.py` (consola de consulta del inventario). |

**Problemas que encontramos al probar y cómo los resolvimos (bueno para contar):**
1. **OpenCV 5 ya no trae `cv2.HOGDescriptor`.** Fijamos `opencv-python<5` en `requirements.txt`.
2. **Las fotos del celular no traían las esquinas en el JSON.** Programamos la detección automática con una máscara de blancos y una apertura morfológica vertical, y la verificamos visualmente en las 6 fotos.
3. **Con umbrales fijos de Canny (50/150), la regla de plaza vacía fallaba según la luz de la foto.** Ahora los umbrales se calculan a partir del brillo de cada foto.

---

## 5. Resultados e interpretación

| Clase | Train | Test | Total |
|---|---:|---:|---:|
| carro | 42 | 15 | 57 |
| moto | 18 | 18 | 36 |
| camioneta | 25 | 8 | 33 |
| cuatrimoto | 16 | 11 | 27 |
| **Total** | **101** | **52** | **153** |

| Métrica | Valor |
|---|---|
| Validación cruzada (4 fotos de train) | 1.000 ± 0.000 |
| **Accuracy en prueba** | **1.000** (52/52) |
| Regla de plaza vacía (`evaluar_libres.py`, test) | 1.000: 12/12 libres y 52/52 ocupadas |
| Regla de plaza vacía (train) | 0.992: 1 error |
| Plazas completas bien clasificadas | 64/64 |

**Interpretación (para decirla con sus palabras):**
- El SVM no confundió ninguna clase, porque las siluetas son muy distintas para HOG: la moto es delgada, la cuatrimoto tiene 4 ruedas anchas, la camioneta tiene la caja con líneas y el carro tiene un techo liso.
- Los casos de **menor confianza** en `predecir_imagen.py` fueron algunas **cuatrimotos** (por ejemplo, `captura_001_C5`) y una **camioneta** (`captura_001_B3`). Su contorno rectangular se parece al de un carro, pero igual se clasificaron bien.
- **El punto débil es la regla de plaza vacía.** En entrenamiento, la moto **A8 de `captura_002`** queda debajo del umbral (0.027 frente a 0.030): es delgada y oscura, tiene pocos bordes y se tomaría como libre. Por eso esa regla tiene 0.992 en entrenamiento. Además, las plazas vacías con manchas (D5 y D6 de `captura_004`) quedan cerca del umbral.

**Limitaciones (decirlas sin que las pregunten suma puntos):**
- Dataset pequeño: 6 fotos de ilustraciones en una pantalla. **No demuestra** que funcione con vehículos reales, lluvia, sombras u oclusiones.
- Con solo 2 fotos de prueba, un solo error cambia bastante el accuracy. Las plazas de una misma foto comparten luz y ángulo, así que no son independientes.
- La detección de esquinas necesita que se vean las líneas de las 4 esquinas de la cuadrícula.
- **Mejoras:** más fotos, vehículos reales, más ángulos e iluminación, y una CNN.

---

## 6. Preguntas probables del docente

| Pregunta | Respuesta corta |
|---|---|
| ¿Qué problema resuelven? | Saber qué vehículo ocupa cada plaza para asignar espacios por tamaño, cobrar la tarifa correcta y medir la ocupación sin un sensor por plaza. |
| ¿Por qué esas 4 clases? | Son los tipos de vehículo con distinto tamaño y tarifa, y se distinguen por la forma. |
| ¿Y la plaza vacía? | No es una clase. La detecta antes una regla de OpenCV (densidad de bordes Canny), cuyo umbral se calcula con las fotos de entrenamiento. |
| ¿Cuántas imágenes usaron? | 6 fotos: 4 de entrenamiento y 2 de prueba. Recortadas por plaza dan 153 imágenes de vehículos: 101 de train y 52 de test. El mínimo era 4 y 2 por clase. |
| ¿Por qué hay más de 6 imágenes por clase si tomaron 6 fotos? | Cada foto tiene 32 plazas. Al recortarlas, cada vehículo es una imagen individual. La guía pide como mínimo 6 por clase y permite más. |
| ¿Cómo aseguran que las de prueba son distintas? | Se separaron por foto completa: las imágenes de prueba salen de las fotos 001 y 004, que no se usaron para entrenar. |
| ¿Se diferencian solo por el color? | No. Los colores son aleatorios y trabajamos en escala de grises; el modelo usa la forma (HOG). |
| ¿Qué hace OpenCV? | Lee y valida, detecta las esquinas, corrige la perspectiva, recorta las plazas, convierte a gris, redimensiona a 64×64, ecualiza y extrae HOG. También detecta las plazas vacías con Canny. |
| ¿Qué es HOG? | Un histograma de orientaciones de bordes por celdas. Resume la silueta del objeto en 1764 números. |
| ¿Por qué SVM? | Es eficaz con pocos datos y muchas características, y lo recomienda la guía. El kernel RBF separa clases no lineales. |
| ¿Dónde se guarda el modelo? | En `modelo/modelo_hog_svm.joblib`. `evaluar_modelo.py`, `predecir_imagen.py` y `predecir_estacionamiento.py` lo cargan sin volver a entrenar. |
| ¿El modelo ve el JSON al predecir? | No. El JSON solo da las etiquetas para entrenar. Al predecir, se lee después, únicamente para comparar. |
| Accuracy 1.000, ¿no es sospechoso? | Es un prototipo con ilustraciones muy diferenciadas y solo 52 imágenes de prueba. No garantiza el mundo real; por eso lo ponemos en las limitaciones. La validación cruzada por foto también dio 1.000, lo que indica que no memorizó una foto concreta. |
| ¿Qué error o confusión vieron? | El SVM no tuvo errores. La debilidad está en la plaza vacía: una moto oscura y delgada (A8 de `captura_002`) queda bajo el umbral de bordes. |
| ¿Usaron IA? | Sí, como apoyo para el código, como permite la guía. Lo ejecutamos, lo verificamos y podemos explicar cada parte. |

---

## 7. Si algo falla durante la demo

| Problema | Solución |
|---|---|
| `No module named cv2` | `.venv\Scripts\python -m pip install -r requirements.txt` |
| `No se reconoce .venv\Scripts\python` | Abrieron la carpeta equivocada: deben verse `comun.py` y `README.md` a la izquierda |
| `module 'cv2' has no attribute 'HOGDescriptor'` | Se instaló OpenCV 5: `.venv\Scripts\python -m pip install "opencv-python<5"` |
| Se abre una ventana pidiendo clics | No se detectaron las esquinas: hagan clic en la esquina exterior de A1, A8, D8 y D1, en ese orden |
| `Foto no encontrada` en la consola | Usen `captura_001` o `captura_004` (las fotos de prueba) |

---

## 8. Checklist final

### Cómo cubrimos la rúbrica (20 puntos, 5 por criterio)

| Criterio | Qué mostrar para el puntaje alto |
|---|---|
| 1. Problema, propósito y clases | Sección 1: un problema concreto (asignar espacios, tarifa y ocupación) y 4 clases que se distinguen por la forma y se justifican por tamaño y tarifa |
| 2. Dataset y OpenCV | Pasos 1–2 de la demo: 6 fotos propias con su JSON, `dataset/train|test/<clase>` con al menos 6 por clase, separación por foto sin duplicados y `preparar_dataset.py` funcionando |
| 3. Entrenamiento, predicción y evaluación | Pasos 3–6: modelo entrenado con nuestros datos, predicciones sobre imágenes no usadas al entrenar, accuracy, matriz e **interpretación** (sección 5) |
| 4. Demostración y dominio técnico | Toda la demo sin tropiezos, explicar las decisiones (sección 4), **las modificaciones** respecto a `cv-lab` y responder las preguntas (sección 6) |

- [ ] Fase 1 copiada en papel (sección 1)
- [ ] Llegar antes de las **15:50**
- [ ] Laptop con el proyecto abierto en VS Code y una pasada completa probada
- [ ] Pestañas abiertas: README, matriz de confusión, foto anotada y generador
- [ ] `enlace_repositorio.txt` entregado en el aula virtual
- [ ] Cada integrante sabe explicar su parte y responder las preguntas de la sección 6
