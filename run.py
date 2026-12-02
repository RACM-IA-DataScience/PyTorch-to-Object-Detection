#!/usr/bin/env python3
"""
Script de ejecución unificada para el proyecto SSD300 (Pascal VOC Object Detection).

Permite:
  1. Ejecutar inferencia en imágenes locales o de prueba (img/).
  2. Iniciar la aplicación web interactiva (Marimo) con soporte para cámara web y subida de fotos.
  3. Evaluar el modelo (mAP sobre Pascal VOC).
  4. Entrenar el modelo (train.py).
"""

import argparse
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def check_and_get_checkpoint(custom_path=None) -> Path:
    """Verifica la existencia del checkpoint del modelo."""
    candidates = [
        custom_path,
        PROJECT_ROOT / "checkpoint_ssd300.pth.tar",
    ]
    for c in candidates:
        if c:
            p = Path(c).expanduser()
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            if p.is_file():
                return p
    return None


def run_inference(
    image_path: str,
    checkpoint_path: str = None,
    min_score: float = 0.4,
    max_overlap: float = 0.45,
    top_k: int = 50,
    output_path: str = "output_detection.jpg",
    device: str = "auto",
    show_image: bool = True,
):
    """Ejecuta detección de objetos en una imagen."""
    ckpt = check_and_get_checkpoint(checkpoint_path)
    if not ckpt:
        print("[ERROR] No se encontró el archivo de checkpoint 'checkpoint_ssd300.pth.tar'.")
        print("Asegúrate de colocarlo en la raíz del proyecto o indicar --checkpoint.")
        return False

    img_file = Path(image_path).expanduser()
    if not img_file.is_absolute():
        img_file = PROJECT_ROOT / img_file
    if not img_file.is_file():
        print(f"[ERROR] No se encontró la imagen: {img_file}")
        return False

    print(f"\n[INFO] Cargando modelo desde: {ckpt.name}")
    print(f"[INFO] Dispositivo solicitado: {device}")

    try:
        from inference import Detector, read_image
        detector = Detector(ckpt, device=device)
        print(f"[INFO] Dispositivo activo: {detector.device}")
        if detector.epoch:
            print(f"[INFO] Época del checkpoint: {detector.epoch}")

        print(f"[INFO] Procesando imagen: {img_file.name} ...")
        with open(img_file, "rb") as f:
            pil_image = read_image(f.read())

        annotated, rows, elapsed = detector.predict(
            pil_image, min_score=min_score, max_overlap=max_overlap, top_k=top_k
        )

        out_file = Path(output_path)
        if not out_file.is_absolute():
            out_file = PROJECT_ROOT / out_file
        annotated.save(out_file)

        print("\n" + "=" * 65)
        print(f" RESULTADOS DE DETECCIÓN (Tiempo: {elapsed:.3f} s)")
        print("=" * 65)
        if rows:
            print(f"{'Clase':<16} {'Confianza':<12} {'Bounding Box (x1, y1, x2, y2)'}")
            print("-" * 65)
            for r in rows:
                bbox_str = f"[{r['x1']}, {r['y1']}, {r['x2']}, {r['y2']}]"
                print(f"{r['Clase']:<16} {r['Confianza (%)']:>5.1f}%      {bbox_str}")
        else:
            print(f"No se detectaron objetos con confianza >= {min_score * 100:.0f}%.")
            print("Sugerencia: Prueba reduciendo --min-score (ej. 0.2 o 0.3).")
        print("=" * 65)
        print(f"\n[✓] Imagen con anotaciones guardada en:\n    {out_file.resolve()}\n")

        if show_image:
            try:
                annotated.show()
            except Exception:
                pass
        return True

    except Exception as e:
        print(f"[ERROR] Falló la inferencia: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_web(edit_mode: bool = False):
    """Inicia la aplicación interactiva de Marimo."""
    app_file = PROJECT_ROOT / "app.py"
    if not app_file.is_file():
        print(f"[ERROR] No se encontró el archivo: {app_file}")
        return

    mode = "edit" if edit_mode else "run"
    print(f"\n[INFO] Iniciando aplicación Web interactiva con Marimo ({mode})...")
    print("[INFO] Abriendo en el navegador...")

    try:
        import marimo  # noqa: F401
        subprocess.run([sys.executable, "-m", "marimo", mode, str(app_file)], cwd=PROJECT_ROOT)
    except ImportError:
        cmd = ["uv", "run", "--extra", "notebook", "marimo", mode, str(app_file)]
        subprocess.run(cmd, cwd=PROJECT_ROOT)


def run_evaluation():
    """Ejecuta el script de evaluación cuantitativa (mAP)."""
    eval_file = PROJECT_ROOT / "eval.py"
    print(f"\n[INFO] Ejecutando evaluación del modelo (mAP) en Pascal VOC...")
    subprocess.run([sys.executable, str(eval_file)], cwd=PROJECT_ROOT)


def run_training():
    """Ejecuta el entrenamiento del modelo."""
    train_file = PROJECT_ROOT / "train.py"
    print(f"\n[INFO] Iniciando entrenamiento (train.py)...")
    subprocess.run([sys.executable, str(train_file)], cwd=PROJECT_ROOT)


def run_create_data_lists():
    """Genera las listas de datos JSON si se tienen los datasets VOC."""
    script = PROJECT_ROOT / "create_data_lists.py"
    print(f"\n[INFO] Creando listas de datos Pascal VOC...")
    subprocess.run([sys.executable, str(script)], cwd=PROJECT_ROOT)


def interactive_menu():
    """Menú interactivo en terminal."""
    while True:
        print("\n" + "=" * 60)
        print("   SSD300 Object Detection - Gestor de Ejecución")
        print("=" * 60)
        print("  1. Detección rápida en imagen de ejemplo (img/000001.jpg)")
        print("  2. Detección en otra imagen de la carpeta 'img/'")
        print("  3. Detección en una imagen personalizada (ingresar ruta)")
        print("  4. Iniciar aplicación Web interactiva (Marimo: Cámara y Fotos)")
        print("  5. Evaluar modelo (calcular mAP sobre conjunto de prueba)")
        print("  6. Entrenar / Continuar entrenamiento (train.py)")
        print("  7. Crear listas de datos VOC (create_data_lists.py)")
        print("  0. Salir")
        print("=" * 60)

        choice = input("Selecciona una opción [0-7]: ").strip()

        if choice == "1":
            sample_img = PROJECT_ROOT / "img" / "000001.jpg"
            run_inference(str(sample_img), min_score=0.4)
        elif choice == "2":
            img_dir = PROJECT_ROOT / "img"
            if not img_dir.is_dir():
                print("[ERROR] No se encontró la carpeta 'img/'.")
                continue
            images = sorted([f.name for f in img_dir.glob("*.jpg")])
            if not images:
                print("[INFO] No se encontraron imágenes .jpg en 'img/'.")
                continue
            print("\nImágenes disponibles:")
            for idx, img_name in enumerate(images[:15], 1):
                print(f"  {idx}. {img_name}")
            sub_choice = input(f"Elige un número [1-{min(len(images), 15)}] o presiona Enter para la primera: ").strip()
            selected = images[0]
            if sub_choice.isdigit() and 1 <= int(sub_choice) <= len(images):
                selected = images[int(sub_choice) - 1]
            run_inference(str(img_dir / selected), min_score=0.4)
        elif choice == "3":
            custom_path = input("Ingresa la ruta de la imagen: ").strip().strip('"').strip("'")
            if custom_path:
                run_inference(custom_path, min_score=0.4)
            else:
                print("[AVISO] No ingresaste ninguna ruta.")
        elif choice == "4":
            run_web(edit_mode=False)
        elif choice == "5":
            run_evaluation()
        elif choice == "6":
            run_training()
        elif choice == "7":
            run_create_data_lists()
        elif choice in ("0", "q", "exit", "salir"):
            print("\n¡Hasta luego!\n")
            break
        else:
            print("\n[!] Opción no válida. Intenta de nuevo.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="SSD300 Object Detection - Runner unificado",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python run.py                                # Abre el menú interactivo
  python run.py --image img/000001.jpg         # Detección sobre una imagen
  python run.py --image img/000022.jpg -s 0.3  # Con umbral de confianza 0.3
  python run.py --web                          # Abre la app web interactiva
  python run.py --eval                         # Evalúa el modelo (mAP)
  python run.py --train                        # Inicia entrenamiento
        """,
    )
    parser.add_argument("-i", "--image", type=str, help="Ruta de la imagen para detección de objetos")
    parser.add_argument("-o", "--output", type=str, default="output_detection.jpg", help="Ruta para guardar imagen resultante")
    parser.add_argument("-c", "--checkpoint", type=str, default=None, help="Ruta del checkpoint (por defecto: checkpoint_ssd300.pth.tar)")
    parser.add_argument("-s", "--min-score", type=float, default=0.4, help="Umbral de confianza mínima (default: 0.4)")
    parser.add_argument("--max-overlap", type=float, default=0.45, help="Solapamiento máximo para NMS (default: 0.45)")
    parser.add_argument("--top-k", type=int, default=50, help="Máximo número de detecciones (default: 50)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Dispositivo (default: auto)")
    parser.add_argument("--web", action="store_true", help="Iniciar aplicación web interactiva con Marimo")
    parser.add_argument("--web-edit", action="store_true", help="Abrir Marimo en modo edición")
    parser.add_argument("--eval", action="store_true", help="Evaluar mAP del modelo en Pascal VOC")
    parser.add_argument("--train", action="store_true", help="Ejecutar entrenamiento")
    parser.add_argument("--no-show", action="store_true", help="No abrir automáticamente la ventana con la imagen resultante")
    return parser.parse_args()


def main():
    args = parse_args()

    # Si se pasa alguna bandera de acción específica
    if args.web:
        run_web(edit_mode=False)
    elif args.web_edit:
        run_web(edit_mode=True)
    elif args.eval:
        run_evaluation()
    elif args.train:
        run_training()
    elif args.image:
        run_inference(
            image_path=args.image,
            checkpoint_path=args.checkpoint,
            min_score=args.min_score,
            max_overlap=args.max_overlap,
            top_k=args.top_k,
            output_path=args.output,
            device=args.device,
            show_image=not args.no_show,
        )
    else:
        # Modo interactivo cuando se ejecuta sin parámetros
        interactive_menu()


if __name__ == "__main__":
    main()
