import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="SSD300 · Detección de Objetos (Pascal VOC)")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    from PIL import UnidentifiedImageError

    try:
        from wigglystuff import WebcamCapture
    except ImportError:
        WebcamCapture = None

    project_root = Path(__file__).resolve().parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from inference import Detector, read_image
    from utils import voc_labels

    return (
        Detector,
        UnidentifiedImageError,
        WebcamCapture,
        mo,
        read_image,
        voc_labels,
    )


@app.cell
def _(mo):
    mo.md("""
    # 🎯 SSD300 · Detección de Objetos en Tiempo Real
    ### **Deep Learning para Visión de Computadoras**
    *Modelo Single Shot MultiBox Detector (SSD300) entrenado sobre el dataset Pascal VOC (20 clases).*

    ---
    ### **Instrucciones:**
    1. Pulsa **Cargar checkpoint** abajo (por defecto busca `checkpoint_ssd300.pth.tar`).
    2. Elige si deseas **Subir una imagen** (puedes arrastrar una foto de la carpeta `img/`) o usar la **Cámara web** en tiempo real.
    3. Ajusta los umbrales de confianza y supresión de no máximos (NMS) para ver las detecciones reactivas.
    """)
    return


@app.cell
def _(mo):
    checkpoint_form = mo.ui.dictionary({
        "ruta": mo.ui.text(value="checkpoint_ssd300.pth.tar", label="Archivo del checkpoint", full_width=True),
        "dispositivo": mo.ui.dropdown(
            options=["auto", "cpu", "cuda", "mps"], value="auto", label="Dispositivo de cómputo"),
    }).form(submit_button_label="Cargar checkpoint")

    _form_view = mo.vstack([
        mo.md("### 1. Carga del Modelo"),
        checkpoint_form,
    ])
    _form_view
    return (checkpoint_form,)


@app.cell
def _(Detector, checkpoint_form, mo):
    mo.stop(checkpoint_form.value is None, mo.md("👉 Pulsa el botón **Cargar checkpoint** arriba para inicializar el detector."))
    detector = None
    _load_error = None
    try:
        detector = Detector(checkpoint_form.value["ruta"], checkpoint_form.value["dispositivo"])
    except Exception as _exc:
        _load_error = str(_exc)
    mo.stop(_load_error is not None, mo.callout(f"Error al cargar el modelo: {_load_error}", kind="danger"))

    _status = mo.callout(
        f"✅ **Modelo cargado con éxito** · Dispositivo activo: `{detector.device}` · "
        f"Época: **{detector.epoch}** · Pasos registrados: **{detector.steps if detector.steps is not None else 'N/A'}** · "
        f"Archivo: `{detector.path.name}`",
        kind="success",
    )
    _status
    return (detector,)


@app.cell
def _(mo):
    source = mo.ui.radio(options=["Subir imagen", "Cámara"], value="Subir imagen", label="Fuente de entrada")
    confidence = mo.ui.slider(start=0.05, stop=0.95, step=0.05, value=0.4, label="Confianza mínima", show_value=True)
    overlap = mo.ui.slider(start=0.1, stop=0.9, step=0.05, value=0.45, label="Solapamiento máximo (NMS)", show_value=True)
    top_k = mo.ui.slider(start=1, stop=100, step=1, value=50, label="Máximo de detecciones (Top-K)", show_value=True)

    _controls_view = mo.vstack([
        mo.md("### 2. Parámetros de Inferencia y Entrada"),
        source,
        mo.hstack([confidence, overlap, top_k], wrap=True),
    ])
    _controls_view
    return confidence, overlap, source, top_k


@app.cell
def _(WebcamCapture, mo, source):
    camera = None
    upload = None
    if source.value == "Cámara":
        if WebcamCapture is not None:
            camera = mo.ui.anywidget(WebcamCapture(interval_ms=2000))
            _input_view = mo.vstack([
                mo.md("📷 **Cámara Web:** Concede permisos en tu navegador. Puedes tomar una captura manual con **Capture** o activar la captura periódica automática (cada 2 s)."),
                camera,
            ])
        else:
            _input_view = mo.callout(
                "⚠️ **La librería `wigglystuff` no está instalada en este entorno Python.**\n\n"
                "Para habilitar el soporte de cámara web: `pip install wigglystuff`\n\n"
                "Por ahora, selecciona la opción **'Subir imagen'** arriba para probar fotos de la carpeta `img/`.",
                kind="warn",
            )
    else:
        upload = mo.ui.file(filetypes=["image/*"], multiple=False, kind="area", label="Selecciona o arrastra una imagen aquí (ej. de la carpeta img/)")
        _input_view = upload
    _input_view
    return camera, upload


@app.cell
def _(UnidentifiedImageError, camera, mo, read_image, source, upload):
    _contents = None
    if source.value == "Cámara":
        if camera is not None:
            mo.stop(bool(camera.error), mo.callout(f"No se pudo acceder a la cámara: {camera.error}. Revisa los permisos del navegador o selecciona 'Subir imagen'.", kind="warn"))
            if camera.image_base64:
                _contents = camera.get_bytes()
        else:
            mo.stop(True, mo.md("⚠️ Selecciona **'Subir imagen'** arriba para continuar."))
    elif upload is not None:
        _contents = upload.contents()

    mo.stop(not _contents, mo.md("ℹ️ *Esperando imagen... Sube un archivo o captura una foto desde la cámara.*"))
    original = None
    _image_error = None
    try:
        original = read_image(_contents)
    except (UnidentifiedImageError, OSError, ValueError) as _exc:
        _image_error = str(_exc)
    mo.stop(_image_error is not None, mo.callout(f"Error al decodificar la imagen: {_image_error}", kind="danger"))
    return (original,)


@app.cell
def _(confidence, detector, mo, original, overlap, top_k):
    _inference_error = None
    annotated, detections, elapsed = None, [], 0.0
    try:
        annotated, detections, elapsed = detector.predict(
            original, min_score=confidence.value, max_overlap=overlap.value, top_k=top_k.value)
    except Exception as _exc:
        _inference_error = str(_exc)
    mo.stop(_inference_error is not None, mo.callout(f"Error durante la inferencia: {_inference_error}", kind="danger"))
    return annotated, detections, elapsed


@app.cell
def _(annotated, detections, elapsed, mo, original):
    _results_view = mo.vstack([
        mo.md(f"### 3. Resultados de Detección\n**{len(detections)} objeto(s) detectado(s)** · Tiempo de inferencia: **{elapsed * 1000:.1f} ms** ({1.0/max(elapsed, 1e-5):.1f} FPS aprox.)"),
        mo.hstack([
            mo.vstack([mo.md("**Imagen Original**"), mo.image(original, width=540)]),
            mo.vstack([mo.md("**Predicción SSD300 (Bounding Boxes)**"), mo.image(annotated, width=540)]),
        ], wrap=True),
        mo.ui.table(detections, selection=None, label="Tabla de Detecciones") if detections else
        mo.callout("No se detectaron objetos que superen el umbral actual. Prueba reduciendo el slider de 'Confianza mínima' (ej. a 0.2 o 0.3).", kind="info"),
    ])
    _results_view
    return


@app.cell
def _(mo, voc_labels):
    _accordion_view = mo.accordion({
        "ℹ️ Información del Modelo y Clases Reconocidas (Pascal VOC)": mo.md(
            f"**20 Clases Detectables:**\n\n`" + "`, `".join(voc_labels) + "`\n\n"
            "**Detalles de la Arquitectura SSD300:**\n"
            "- **Backbone:** VGG-16 truncada con capas auxiliares convolucionales.\n"
            "- **Feature Maps Multiescala:** Detección de objetos pequeños en capas $38\\times 38$ hasta grandes en capas $1\\times 1$.\n"
            "- **Priors Totales:** 8732 anchor boxes predefinidas con múltiples relaciones de aspecto ($1:1, 1:2, 2:1, 1:3, 3:1$).\n"
            "- **Post-procesamiento:** Supresión de No Máximos (NMS) por clase para eliminar cajas redundantes."
        ),
    })
    _accordion_view
    return


if __name__ == "__main__":
    app.run()
