<p align="center">
  <img src="img/banner.png" alt="RACM — Detección Multiobjeto: SSD300 en PyTorch (Pascal VOC)" width="100%" />
</p>

# Detección de Objetos Multiobjeto con SSD300 en PyTorch (Pascal VOC)

**Universidad de Guadalajara | Centro Universitario de Guadalajara (CUGDL)**  
**Licenciatura en Inteligencia Artificial y Ciencia de los Datos · 5to Semestre**  
**Materia:** Deep Learning para Visión de Computadoras  
**Profesor:** Mtro. Iván Toledano  
**Autor:** Roberto Alejandro Chagra Martínez (Código: `208447128`)

---

## Descripción General

Implementación, entrenamiento, evaluación y despliegue interactivo de la arquitectura **Single Shot MultiBox Detector (SSD300)** en **PyTorch** sobre el benchmark **Pascal VOC 2007 + 2012** (20 clases + clase fondo).

El proyecto integra:
- **Red SSD300 (`model.py`)**: Backbone **VGG-16 modificada** (convoluciones *atrous* en `conv6`/`conv7` y normalización L2 aprendible en `Conv4_3`) + capas auxiliares multiescala (`Conv8_2` a `Conv11_2`), **26.29 M parámetros** y **8,732 cajas prior (*anchors*)**.
- **Función de pérdida (`MultiBoxLoss`)**: Regresión de cajas con *Smooth L1* + clasificación con *Cross-Entropy* y **Hard Negative Mining** (proporción 3:1).
- **Motor de inferencia unificado (`inference.py`)**: Corrección automática de orientación EXIF, decodificación de *priors* y Supresión de No Máximos vectorizada por clase (`torchvision.ops.batched_nms`).
- **Interfaz Web Reactiva en Marimo (`app.py`)**: Subida de imágenes locales, soporte de cámara web (`wigglystuff.WebcamCapture`), ajuste en vivo de confianza mínima, umbral NMS y Top-K, vista comparativa lado a lado y tabla de coordenadas.
- **Lanzador CLI + Menú Interactivo (`run.py` / `ejecutar.bat`)**: Punto único para inferencia, app web, evaluación `mAP`, entrenamiento y generación de listas VOC.

---

## Resultados Reales del Checkpoint (Época 87 · 24,000 pasos SGD)

Evaluación cualitativa y de latencia en CPU (`min_score=0.35`, `max_overlap=0.45`, `top_k=50`) sobre muestras limpias de `VOC2007 test` ([`docs/report_assets/detections_summary.json`](docs/report_assets/detections_summary.json)):

| Imagen | Detecciones | Confianza Máx. | Latencia CPU | Clases Detectadas |
| :--- | :---: | :---: | :---: | :--- |
| `000001.jpg` | 2 | 95.9% | 331.6 ms* | `person` (95.9%), `dog` (55.5%) |
| `000022.jpg` | 2 | 97.5% | 289.3 ms | `horse` (97.5%), `person` (62.1%) |
| `000062.jpg` | 1 | **99.8%** | 303.7 ms | `sheep` (99.8%) |
| `000069.jpg` | 3 | 89.7% | 295.1 ms | `person` (89.7%), `boat` ×2 (68.2%, 36.6%) |
| `000082.jpg` | 2 | 99.0% | 327.4 ms | `car` ×2 (99.0%, 95.9%) |
| `000144.jpg` | 5 | 97.0% | 293.1 ms | `person` ×3 (97.0%–89.2%), `diningtable` (65.2%), `chair` (46.1%) |
| **Promedio (en caliente)** | **2.5** | **96.5%** | **301.7 ms** | **15 detecciones totales (~3.3 FPS en CPU)** |

*\*La primera imagen incluye inicialización de buffers (warm-up).*

<p align="center">
  <img src="docs/report_assets/det_000001.jpg" width="31%" alt="Detección 000001" />
  <img src="docs/report_assets/det_000022.jpg" width="31%" alt="Detección 000022" />
  <img src="docs/report_assets/det_000144.jpg" width="31%" alt="Detección 000144" />
</p>

---

## Documentación y Reporte Técnico

- **Reporte Técnico Oficial (PDF, 6 páginas):** [`REPORTE_TECNICO_SSD300.pdf`](REPORTE_TECNICO_SSD300.pdf)
- **Diagrama de flujo de la aplicación Marimo (Mermaid):** [`docs/diagrama_de_flujo.mmd`](docs/diagrama_de_flujo.mmd)
- **Evidencia visual y métricas JSON:** [`docs/report_assets/`](docs/report_assets/)

---

## Estructura del Repositorio

```text
.
├── app.py                        # Aplicación web interactiva en Marimo (imágenes + cámara web)
├── inference.py                  # Módulo unificado de inferencia (Detector, EXIF, batched_nms)
├── run.py                        # Lanzador unificado CLI + menú interactivo
├── model.py                      # Arquitectura SSD300 (VGG-16 + capas auxiliares + MultiBoxLoss)
├── utils.py                      # Transformaciones, IoU, priors, mAP y mapa de clases VOC
├── datasets.py                   # Dataset PyTorch para Pascal VOC 2007/2012
├── create_data_lists.py          # Generador de índices TRAIN/TEST JSON locales
├── train.py                      # Entrenamiento y reanudación del modelo SSD300
├── eval.py                       # Evaluación cuantitativa (mAP) sobre VOC2007 test
├── label_map.json                # Mapeo oficial de las 20 clases Pascal VOC + background
├── ejecutar.bat                  # Lanzador directo en Windows (menú unificado)
├── ejecutar_marimo.bat           # Lanzador directo en Windows (interfaz web Marimo)
├── ejecutar_marimo.sh            # Lanzador directo en Linux/macOS (interfaz web Marimo)
├── img/                          # 19 imágenes limpias de prueba (VOC2007 test)
├── docs/                         # Diagrama de flujo y resultados visuales del reporte
├── REPORTE_TECNICO_SSD300.pdf    # Reporte técnico completo del proyecto
├── pyproject.toml                # Configuración del proyecto (uv / PEP 621)
├── requirements.txt              # Dependencias pip
├── LICENSE                       # Licencia MIT
└── .gitignore                    # Exclusión de datasets, checkpoints >100 MB y cachés
```

---

## Instalación y Uso Rápido

### 1. Instalar dependencias

Con `uv` (recomendado):
```bash
uv sync --extra notebook
```

O con `pip` en un entorno virtual:
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Obtener el checkpoint del modelo (>100 MB)

Por el límite de 100 MB por archivo de GitHub, el checkpoint entrenado `checkpoint_ssd300.pth.tar` (210.5 MB, época 87 / 24,000 pasos) y el dataset `data/VOCdevkit*` están excluidos en `.gitignore`.

Para ejecutar inferencia o evaluación:
- Coloca `checkpoint_ssd300.pth.tar` en la raíz del proyecto (disponible en GitHub Releases / Google Drive del curso, o generable con `python train.py`).

### 3. Ejecutar la aplicación

#### Aplicación Web Interactiva (Marimo)
- **Windows (1 clic):** doble clic en `ejecutar_marimo.bat`
- **Terminal:**
  ```bash
  marimo run app.py
  # o mediante el lanzador unificado:
  python run.py --web
  ```
- **Modo editor interactivo:**
  ```bash
  marimo edit app.py
  ```

#### Lanzador Unificado (Menú Interactivo y CLI)
- **Windows (1 clic):** doble clic en `ejecutar.bat`
- **Menú interactivo en terminal:**
  ```bash
  python run.py
  ```
- **Inferencia rápida sobre una imagen:**
  ```bash
  python run.py --image img/000001.jpg --min-score 0.4 --output output_detection.jpg
  ```
- **Evaluar `mAP` o entrenar (requiere Pascal VOC en `data/`):**
  ```bash
  python create_data_lists.py
  python run.py --eval
  python run.py --train
  ```

---

## Clases Reconocidas (Pascal VOC — 20 Clases)

- **Personas y animales (7):** `person`, `bird`, `cat`, `cow`, `dog`, `horse`, `sheep`
- **Vehículos (7):** `aeroplane`, `bicycle`, `boat`, `bus`, `car`, `motorbike`, `train`
- **Interiores y objetos (6):** `bottle`, `chair`, `diningtable`, `pottedplant`, `sofa`, `tvmonitor`

---

## Referencias y Créditos

- Liu, W., et al. (2016). *SSD: Single Shot MultiBox Detector*. ECCV 2016 ([arXiv:1512.02325](https://arxiv.org/abs/1512.02325)).
- Simonyan, K., & Zisserman, A. (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG-16)*. ICLR 2015.
- Everingham, M., et al. (2010). *The Pascal Visual Object Classes (VOC) Challenge*. IJCV.
- Base de código original en PyTorch: Sagar Vinodababu ([`sgrvinod/a-PyTorch-Tutorial-to-Object-Detection`](https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection)), bajo licencia MIT.
