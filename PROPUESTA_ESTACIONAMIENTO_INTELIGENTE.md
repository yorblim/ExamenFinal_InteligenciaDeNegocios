# Propuesta de proyecto: Estacionamiento Inteligente

**Examen final – Unidad 4, Inteligencia de Negocios**
**Ejes:** Machine Learning y Visión por computadora
**Integrantes del grupo:** Oscar Ailthoon Espinoza Nieto, Jorcaef Vicente Rivera Cusihuaman, Iarley Josue Ramirez Lligua, Wilder Ronald Ccasani Quispe

---

## 1. Descripción y problema

Los estacionamientos pequeños y medianos controlan la ocupación de forma manual o con sensores costosos por plaza. Esto dificulta saber en tiempo real cuántos espacios hay libres, de qué tipo son y cómo se usa el lugar a lo largo del día.

Este proyecto propone un sistema que, a partir de una **fotografía del estacionamiento**, identifica el estado de cada plaza (libre u ocupada y por qué tipo de vehículo) y permite **consultar esa información** mediante una interfaz.

## 2. Propósito de la recolección de datos

Las fotografías y sus etiquetas se recolectan para entrenar un modelo que clasifique cada plaza y alimente un inventario de ocupación. Con ese inventario se busca:

- Conocer cuántas plazas están **libres** y cuáles.
- Distinguir **carros, motos, camionetas y cuatrimotos** para asignar espacios según el tipo de vehículo.
- Calcular el **porcentaje de ocupación** por fila y total, como insumo para decisiones de negocio (tarifas, horarios pico, ampliación).

## 3. Fuente de datos

Se utilizará la misma lógica del proyecto de la tienda:

- **Generador de objetos del mundo real:** una maqueta digital de estacionamiento de 4 filas × 8 columnas (32 plazas) con ilustraciones de vista cenital para cada categoría, con distribuciones configurables.
- **Fotografías con el celular:** se fotografía la pantalla del generador en horizontal, con las cuatro esquinas de la cuadrícula visibles, variando moderadamente ángulo e iluminación.
- Cada foto va acompañada de un **JSON de referencia** con la clase real de cada plaza. El mismo nombre base para ambos (`captura_001.jpg` / `captura_001.json`).

### Clases

| Clase | Descripción |
|---|---|
| `carro` | Vehículo liviano. |
| `moto` | Motocicleta. |
| `camioneta` | Vehículo grande o pickup, con caja de carga. |
| `cuatrimoto` | Cuatrimoto (ATV): vehículo pequeño de cuatro ruedas anchas y manubrio. |

El modelo clasifica **exactamente 4 clases**. La plaza vacía no es una clase del modelo: se detecta con una regla de OpenCV (densidad de bordes Canny, con un umbral calculado a partir de los datos de entrenamiento) y solo sirve para el inventario de ocupación.

### Volumen previsto

| Conjunto | Fotos | Plazas etiquetadas |
|---|---|---|
| Entrenamiento (`captura_002`, `003`, `005`, `006`) | 4 | 128 (101 vehículos) |
| Prueba (`captura_001`, `004`, no usadas al entrenar) | 2 | 64 (52 vehículos) |

Se tomaron **6 fotografías con el celular** a la pantalla del generador, con distribuciones distintas: equilibrada, casi vacía, llena, predominio de carros, de motos y de camionetas. La separación es **4 fotos para entrenamiento y 2 para prueba**, por foto completa.

## 4. Procesamiento con OpenCV

1. **Lectura** de la fotografía JPG.
2. **Detección automática de las 4 esquinas** de la cuadrícula (máscara de blancos en HSV + apertura morfológica vertical para aislar las líneas de las plazas). Si falla, se marcan con 4 clics.
3. **Corrección de perspectiva** (`getPerspectiveTransform` + `warpPerspective`) para obtener una vista frontal uniforme.
4. **Segmentación en 32 recortes**, uno por plaza.
5. **Normalización:** redimensionado a 64×64 y conversión a escala de grises.
6. **Extracción de características HOG** (`cv2.HOGDescriptor`) para cada recorte.

## 5. Modelo de Machine Learning

- **Algoritmo:** HOG (`cv2.HOGDescriptor`) + SVM (`SVC` de scikit-learn, kernel RBF, con `StandardScaler`).
- **Tarea:** clasificación multiclase de cada vehículo (4 clases: `carro`, `moto`, `camioneta`, `cuatrimoto`); antes, la regla de OpenCV separa las plazas vacías.
- **Entrenamiento:** 4 fotografías (101 vehículos), separando por fotografía (no por recorte) para evitar fuga de información entre entrenamiento y validación.
- **Evaluación:** sobre las 2 fotografías reservadas (52 vehículos). El modelo recibe solo los JPG; los JSON se abren **después** de predecir, exclusivamente para calcular métricas.
- **Métricas:** accuracy, precisión, recall y F1 por clase, y matriz de confusión.
- **Salida:** `inventario_por_foto.json` con el estado estimado de cada plaza.

Ejemplo de inventario generado:

```json
{
  "captura_031": {
    "total": 32,
    "libres": 11,
    "ocupacion_pct": 65.6,
    "conteo": {"libre": 11, "carro": 11, "moto": 4, "camioneta": 3, "cuatrimoto": 3},
    "plazas": [["carro", "libre", "moto", "..."]]
  }
}
```

## 6. Interfaz de consulta

Interfaz de **consola** que lee los resultados del modelo y responde preguntas sobre el estacionamiento.

| Comando | Respuesta |
|---|---|
| `resumen <foto>` | Total de plazas, libres, ocupadas y % de ocupación. |
| `libres <foto>` | Lista de plazas libres (fila y columna). |
| `contar <foto> <clase>` | Cantidad de plazas de una clase. |
| `donde <foto> <clase>` | Ubicación de todos los vehículos de esa clase. |
| `comparar` | Ocupación de todas las fotos en una tabla. |
| `mapa <foto>` | Dibujo en texto de la cuadrícula 4×8. |
| `salir` | Cierra el programa. |

Ejemplo de uso:

```text
> resumen captura_031
Plazas: 32 | Libres: 11 | Ocupadas: 21 | Ocupación: 65.6%
> libres captura_031
Libres: F1-C3, F1-C7, F2-C1, ...
> contar captura_031 moto
Motos: 4
```

*(Opcional si sobra tiempo: versión visual con la foto anotada o una página HTML.)*

## 7. Flujo general

```text
Foto (celular) ──► OpenCV: esquinas + perspectiva + 32 recortes ──► HOG
        │                                                            │
   JSON real (solo para evaluar)                              SVM entrenado
        │                                                            │
        └──────► Métricas ◄── Predicción por plaza ──► Inventario JSON ──► Consola
```

## 8. Entregables

- Código fuente (preparación del dataset, entrenamiento, predicción/evaluación, consola).
- 4 fotos de entrenamiento y 2 de prueba, con sus JSON (se suben al repositorio, organizadas por clase en `dataset/train` y `dataset/test`).
- Informe de evaluación con métricas y matriz de confusión.
- Demostración de la interfaz de consulta.
- Conclusión breve sobre rendimiento y limitaciones.

## 9. Alcance y limitaciones

- La evaluación es **exploratoria**: 64 plazas en 2 fotografías.
- Las plazas de una misma foto comparten iluminación y ángulo, por lo que **no son observaciones independientes**.
- Se usan ilustraciones controladas; **no se demuestra** reconocimiento de vehículos reales ni condiciones como lluvia, sombras fuertes u oclusiones.
- Mejoras futuras: más fotos, más variedad de iluminación, detección de esquinas más robusta y un clasificador más robusto (por ejemplo, una red convolucional).

## 10. Distribución de tareas

| Integrante | Responsabilidad |
|---|---|
| Oscar Ailthoon Espinoza Nieto | Generador y capturas, repositorio y entrega |
| Jorcaef Vicente Rivera Cusihuaman | Procesamiento OpenCV: `comun.py` y `preparar_dataset.py` |
| Iarley Josue Ramirez Lligua | Entrenamiento y evaluación: `entrenar_modelo.py` y `evaluar_modelo.py` |
| Wilder Ronald Ccasani Quispe | Predicción, consola de consulta, README e interpretación de resultados |
