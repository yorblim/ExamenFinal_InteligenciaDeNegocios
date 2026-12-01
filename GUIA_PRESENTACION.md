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
8. [Rúbrica y checklist final](#8-rúbrica-y-checklist-final)

---

## 1. Fase 1 – Planificación en aula

No hace falta laptop: copien esto en papel o en el celular.

**1. Problema y propósito.** Los estacionamientos controlan la ocupación a mano o con sensores costosos en cada plaza. No saben qué plazas están libres ni qué tipo de vehículo ocupa cada una. Con una foto cenital del estacionamiento (4 filas × 8 plazas) clasificamos cada plaza para **saber la ocupación, asignar espacios según el tamaño y cobrar la tarifa correcta**.

**2. Clases (5).** Se diferencian por la forma, no por el color:

| Clase | Rasgo de forma |
|---|---|
| `carro` | Rectángulo mediano con parabrisas, techo y luneta |
| `moto` | Delgada y alargada, dos ruedas en línea y manubrio |
| `camioneta` | La más grande, con cabina y caja de carga con líneas |
| `cuatrimoto` | Pequeña, con 4 ruedas anchas a la vista y manubrio |
| `libre` | Plaza vacía: solo pavimento y el código de la plaza |

> La guía pide 4 clases. Agregamos `libre` como quinta clase para que el mismo modelo mida también la ocupación. Si el docente lo pregunta, ver la sección 6.

**3. Obtención de imágenes.** Modalidad B, generador propio: una página HTML + JavaScript (`parking-generator/index.html`) que dibuja el estacionamiento y exporta un JSON con la clase de cada plaza. Fotografiamos la pantalla con el celular.

**4. Plan de imágenes.** 6 fotos con distribuciones distintas: **4 para entrenamiento y 2 para prueba**, separadas por foto completa. Cada foto se recorta en 32 plazas, y cada plaza se guarda como imagen individual en `dataset/train/<clase>` o `dataset/test/<clase>`.

**5. Resultado esperado.** Un modelo HOG + SVM que clasifique cada plaza, con accuracy y matriz de confusión, más un inventario por foto (plazas libres, cuántos vehículos de cada tipo y dónde están) que se consulta desde la terminal de VS Code.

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
- Explicar el problema y las 5 clases (sección 1).
- Abrir `parking-generator/index.html` en el navegador (clic derecho → *Revelar en el Explorador de archivos* → doble clic). Cambiar algunas plazas y pulsar *Nueva apariencia*.
- Abrir una foto de `capturas/entrenamiento/` y su `.json`.

> **Qué decir:** "El generador cambia la posición, la orientación y el color de cada vehículo. Las clases se distinguen por la forma, y la imagen no muestra el nombre de la clase, solo el código de la plaza. Tomamos 6 fotos de la pantalla con el celular, y cada una tiene un JSON con la clase real de cada plaza."

### Paso 2 – Preparar el dataset · Jorcaef (1–2 min)
```powershell
.venv\Scripts\python preparar_dataset.py
```
Muestra las fotos procesadas y la **tabla de imágenes por clase**. Después, abrir en el explorador `dataset/train/moto/` y `dataset/test/libre/`.

**Para mostrar el corte con los nombres de las clases en cada plaza:**
```powershell
.venv\Scripts\python preparar_dataset.py --manual
```
En cada foto, hacer clic en las 4 esquinas: ① arriba a la izquierda de A1, ② arriba a la derecha de A8, ③ abajo a la derecha de D8 y ④ abajo a la izquierda de D1. Aparece la foto enderezada con cada plaza recuadrada y su clase escrita (carro, moto, libre…). Pulsar **Enter** si está bien o **R** para volver a marcar. Para verlo sin clics, con las esquinas automáticas: `preparar_dataset.py --ver`. Las imágenes quedan en `resultados/etiquetadas/`.

> **Qué decir:** "OpenCV lee y valida cada foto y detecta solo las 4 esquinas de la cuadrícula usando las líneas blancas. Luego corrige la perspectiva y recorta las 32 plazas. Cada recorte se guarda en la carpeta de su clase, y el nombre de la carpeta es la etiqueta. Usamos 4 fotos para entrenamiento y 2 para prueba, separadas por foto, así que ninguna imagen de prueba sale de una foto de entrenamiento. Tenemos 128 imágenes de entrenamiento y 64 de prueba."

### Paso 3 – Entrenar · Iarley (1 min)
```powershell
.venv\Scripts\python entrenar_modelo.py
```
Muestra 128 imágenes, 1764 características HOG y la validación cruzada (0.836 ± 0.266).

> **Qué decir:** "Cada imagen se pasa a gris, se lleva a 64×64 y se ecualiza. HOG la convierte en 1764 números que describen la silueta. Con eso entrenamos un SVM con kernel RBF para las 5 clases. La validación cruzada se agrupa por foto. Un fold bajó a 0.375 porque la foto 002, casi vacía, tiene 22 de las 27 plazas libres de entrenamiento: sin ella, el modelo casi no ve plazas libres. El modelo se guarda en `modelo/modelo_hog_svm.joblib`."

### Paso 4 – Evaluar con las imágenes de prueba · Iarley (1 min)
```powershell
.venv\Scripts\python evaluar_modelo.py
```
Muestra el accuracy (0.969), el reporte por clase, la matriz de confusión y los 2 errores. Abrir `resultados/matriz_confusion.png`.

> **Qué decir:** "Con las 64 imágenes de prueba, que el modelo nunca vio, el accuracy fue 0.969. Los 4 tipos de vehículo no se confundieron entre sí. Los únicos 2 errores son motos que el modelo tomó como plaza libre."

### Paso 5 – Predecir imágenes individuales · Wilder (1 min)
```powershell
.venv\Scripts\python predecir_imagen.py dataset\test\libre\captura_004_D1.png
```
```powershell
.venv\Scripts\python predecir_imagen.py dataset\test\moto
```
La segunda muestra las 18 motos de prueba: 16 con ✓ y las 2 que salieron `libre` con ✗.

### Paso 6 – Predecir el estacionamiento completo · Wilder (1 min)
```powershell
.venv\Scripts\python predecir_estacionamiento.py
```
Abrir `resultados/anotadas/captura_004_anotada.jpg`: cada plaza aparece con un recuadro y la clase predicha. Señalar la plaza **B2**, que es una moto marcada como libre.

> **Qué decir:** "El SVM clasifica las 32 plazas de la foto. El JSON real se lee solo después de predecir, para comparar. Cada foto de prueba salió 31 de 32."

### Paso 7 – Consola de consulta · Wilder (1 min)
```powershell
.venv\Scripts\python consulta.py
```
Dentro de la consola:
```text
resumen captura_004
contar captura_004 libre
libres captura_004
donde captura_004 camioneta
mapa captura_004
comparar
salir
```

> **Qué decir:** "Esta es la información de negocio: ocupación, plazas libres y cuántos vehículos hay de cada tipo y dónde, para asignar espacios y cobrar la tarifa."

### Paso 8 – Interpretación y limitaciones · Todos (1 min)
Ver la sección 5.

---

## 4. Cómo funciona el código

| Archivo | Para qué sirve |
|---|---|
| `comun.py` | Funciones compartidas: lectura, validación, esquinas, perspectiva, recortes y HOG |
| `preparar_dataset.py` | Arma `dataset/train` y `dataset/test` con las 5 clases |
| `entrenar_modelo.py` | Entrena HOG + SVM y guarda el modelo |
| `evaluar_modelo.py` | Accuracy, reporte y matriz de confusión con `dataset/test` |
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
6. **HOG** (`cv2.HOGDescriptor`, ventana 64×64, celdas de 8×8, 9 orientaciones): calcula 1764 valores que describen las orientaciones de los bordes, es decir, la silueta. Una plaza `libre` casi no tiene bordes, salvo el código pintado.
7. **SVM** (`StandardScaler` + `SVC` con kernel RBF, C=10):
   - Funciona bien con pocos datos y muchas características.
   - El kernel RBF separa clases que no son linealmente separables.
   - `StandardScaler` pone todas las características en la misma escala.

### Modificaciones respecto al proyecto de la tienda (`cv-lab`)

La rúbrica (criterio 4) pide explicar **las modificaciones realizadas**. Esto es lo que cambiamos respecto a los archivos de referencia que nombra la guía (sección 4.4):

| Referencia | Qué cambiamos y por qué |
|---|---|
| `cv-lab/preparar_dataset.py` (cuadrícula 4×8 de un anaquel) | Nuestro `preparar_dataset.py` sigue partiendo de una foto 4×8, pero ahora **guarda cada plaza como imagen individual** en `dataset/train/<clase>/` o `dataset/test/<clase>/`, como pide la guía. Además, **detecta solo las esquinas** de la cuadrícula con las líneas blancas (`detectar_esquinas`) y renombra `auto` a `carro`. |
| `cv-lab/entrenar_modelo.py` | Clases nuevas (`carro`, `moto`, `camioneta`, `cuatrimoto`, `libre`). Las imágenes se leen desde las carpetas, y **el nombre de la carpeta es la etiqueta**. Train y test se **separan por foto completa** (4 y 2). La validación cruzada usa `GroupKFold` por foto. Se agregó `equalizeHist` por las diferencias de luz de las fotos con celular. |
| `cv-lab/predecir_anaqueles.py` | Ahora hay dos programas: **`predecir_imagen.py`**, que recibe **imágenes individuales** como pide la guía, y `predecir_estacionamiento.py`, que aplica el modelo a una foto completa para el inventario. |
| Nuevo | `evaluar_modelo.py` (accuracy, reporte y matriz de confusión sobre `dataset/test`) y `consulta.py` (consola de consulta del inventario). |

**Problemas que encontramos al probar y cómo los resolvimos (bueno para contar):**
1. **OpenCV 5 ya no trae `cv2.HOGDescriptor`.** Fijamos `opencv-python<5` en `requirements.txt`.
2. **Las fotos del celular no traían las esquinas en el JSON.** Programamos la detección automática y la verificamos visualmente en las 6 fotos.
3. **Plaza vacía.** Primero la detectábamos con una regla aparte de bordes Canny, fuera del modelo. Después decidimos convertirla en la **quinta clase `libre`**, para que un solo modelo haga todo. Así apareció la confusión `moto` → `libre`, que explicamos en los resultados.

---

## 5. Resultados e interpretación

| Clase | Train | Test | Total |
|---|---:|---:|---:|
| carro | 42 | 15 | 57 |
| moto | 18 | 18 | 36 |
| camioneta | 25 | 8 | 33 |
| cuatrimoto | 16 | 11 | 27 |
| libre | 27 | 12 | 39 |
| **Total** | **128** | **64** | **192** |

| Métrica | Valor |
|---|---|
| Validación cruzada (4 fotos de train) | 0.836 ± 0.266 (folds: 1.000, 1.000, 0.969, 0.375) |
| **Accuracy en prueba** | **0.969** (62/64) |
| Recall de `moto` / precisión de `libre` | 0.889 / 0.857 |
| Plazas completas bien clasificadas | 62/64 (31/32 en cada foto) |

**Interpretación (para decirla con sus palabras):**
- **Entre los 4 vehículos no hubo ninguna confusión.** Sus siluetas son muy distintas para HOG.
- **La única confusión es `moto` → `libre`** (`captura_001_A8` y `captura_004_B2`). La moto es delgada y ocupa poco de la plaza, así que el recorte es casi todo pavimento, como una plaza vacía. Por eso, de 14 predicciones de `libre`, 2 eran motos (precisión 0.857).
- **Para el negocio**, esas plazas se informarían como libres estando ocupadas, así que el sistema sobrestima un poco las plazas libres.
- **La validación cruzada irregular** (un fold de 0.375) se debe a que la foto 002, casi vacía, concentra 22 de las 27 plazas libres de entrenamiento. Sin ella, el modelo casi no ve plazas libres y las confunde con motos. Conclusión: **las plazas libres deben estar repartidas en varias fotos**.

**Limitaciones (decirlas sin que las pregunten suma puntos):**
- Dataset pequeño: 6 fotos de ilustraciones en una pantalla. **No demuestra** que funcione con vehículos reales, lluvia, sombras u oclusiones.
- Con solo 2 fotos de prueba, un error cambia bastante el accuracy. Las plazas de una misma foto comparten luz y ángulo, así que no son independientes.
- `moto` y `libre` se confunden. Haría falta más ejemplos de motos y plazas libres en más fotos.
- **Mejoras:** más fotos, vehículos reales, más ángulos e iluminación, y una CNN.

---

## 6. Preguntas probables del docente

| Pregunta | Respuesta corta |
|---|---|
| ¿Qué problema resuelven? | Saber qué plazas están libres y qué vehículo ocupa cada una, para medir la ocupación, asignar espacios por tamaño y cobrar la tarifa correcta sin un sensor por plaza. |
| **La guía pedía 4 clases, ¿por qué tienen 5?** | Las 4 clases de vehículo cumplen lo pedido. Agregamos `libre` porque, para el negocio, la plaza vacía es tan importante como el tipo de vehículo, y así un solo modelo da la ocupación completa. Es una decisión del equipo, y la evaluamos igual que las demás clases. |
| ¿Cuántas imágenes usaron? | 6 fotos: 4 de entrenamiento y 2 de prueba. Recortadas por plaza dan 192 imágenes: 128 de train y 64 de test. Todas las clases superan el mínimo de 4 y 2. |
| ¿Por qué hay más de 6 imágenes por clase si tomaron 6 fotos? | Cada foto tiene 32 plazas. Al recortarlas, cada plaza es una imagen individual. La guía pide como mínimo 6 por clase y permite más. |
| ¿Cómo aseguran que las de prueba son distintas? | Se separaron por foto completa: las imágenes de prueba salen de las fotos 001 y 004, que no se usaron para entrenar. |
| ¿Se diferencian solo por el color? | No. Los colores son aleatorios y trabajamos en escala de grises; el modelo usa la forma (HOG). |
| ¿Qué hace OpenCV? | Lee y valida, detecta las esquinas, corrige la perspectiva, recorta las plazas, convierte a gris, redimensiona a 64×64, ecualiza y extrae HOG. |
| ¿Qué es HOG? | Un histograma de orientaciones de bordes por celdas. Resume la silueta del objeto en 1764 números. |
| ¿Por qué SVM? | Es eficaz con pocos datos y muchas características, y lo recomienda la guía. El kernel RBF separa clases no lineales. |
| ¿Dónde se guarda el modelo? | En `modelo/modelo_hog_svm.joblib`. `evaluar_modelo.py`, `predecir_imagen.py` y `predecir_estacionamiento.py` lo cargan sin volver a entrenar. |
| ¿El modelo ve el JSON al predecir? | No. El JSON solo da las etiquetas para entrenar. Al predecir, se lee después, únicamente para comparar. |
| ¿Qué confusión vieron? | `moto` → `libre` en 2 casos. La moto es delgada y su recorte es casi todo pavimento, como una plaza vacía. |
| ¿Por qué la validación cruzada salió 0.836 y la prueba 0.969? | En un fold quedó fuera la foto 002, que tiene casi todas las plazas libres de entrenamiento, y el modelo entrenó con muy pocos ejemplos de `libre`. Muestra que hay que repartir mejor las plazas libres entre las fotos. |
| ¿Cómo lo mejorarían? | Más fotos con plazas libres y motos en distintas posiciones, vehículos reales, y probar una CNN. |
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

## 8. Rúbrica y checklist final

### Cómo cubrimos la rúbrica (20 puntos, 5 por criterio)

| Criterio | Qué mostrar para el puntaje alto |
|---|---|
| 1. Problema, propósito y clases | Sección 1: un problema concreto (ocupación, asignar espacios y tarifa), clases que se distinguen por la forma y la justificación de la quinta clase `libre` |
| 2. Dataset y OpenCV | Pasos 1–2 de la demo: 6 fotos propias con su JSON, `dataset/train|test/<clase>` con al menos 6 por clase, separación por foto sin duplicados y `preparar_dataset.py` funcionando |
| 3. Entrenamiento, predicción y evaluación | Pasos 3–6: modelo entrenado con nuestros datos, predicciones sobre imágenes no usadas al entrenar, accuracy, matriz e **interpretación de la confusión `moto` → `libre`** (sección 5) |
| 4. Demostración y dominio técnico | Toda la demo sin tropiezos, explicar las decisiones (sección 4), **las modificaciones** respecto a `cv-lab` y responder las preguntas (sección 6) |

### Checklist
- [ ] Fase 1 copiada en papel (sección 1)
- [ ] Llegar antes de las **15:50**
- [ ] Laptop con el proyecto abierto en VS Code y una pasada completa probada
- [ ] Pestañas abiertas: README, matriz de confusión, foto anotada y generador
- [ ] `enlace_repositorio.txt` entregado en el aula virtual
- [ ] Cada integrante sabe explicar su parte y responder las preguntas de la sección 6
