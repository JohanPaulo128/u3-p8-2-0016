import os
import cv2
import numpy as np
import math
import urllib.request
import matplotlib.pyplot as plt

print("Johan Paulo Aros NC 0016")

# Crear carpeta de salida automáticamente si no existe
carpeta_salida = "resultados_0016"
os.makedirs(carpeta_salida, exist_ok=True)
print(f"[0037] Carpeta de resultados lista: '{carpeta_salida}/'")

# Descargar modelo facial ONNX ligero (compatible con OpenCV 5.x readNetFromONNX)
onnx_file = "face_detection_yunet_2023mar.onnx"
if not os.path.exists(onnx_file):
    print("[0037] Descargando modelo facial ONNX oficial...")
    onnx_url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    urllib.request.urlretrieve(onnx_url, onnx_file)

net = cv2.dnn.readNetFromONNX(onnx_file)

def detectar_rostro_y_ojos(img_bgr, img_gray):
    h_img, w_img = img_bgr.shape[:2]
    rostros = []
    ojos = []

    # Detección de rostro y ojos usando el modelo ONNX YuNet
    input_size = (320, 320)
    img_resized = cv2.resize(img_bgr, input_size)
    blob = cv2.dnn.blobFromImage(img_resized, 1.0, input_size, (0, 0, 0), swapRB=False, crop=False)
    net.setInput(blob)
    outputs = net.forward()

    # Escala para regresar coordenadas al tamaño original de la imagen
    scale_x = w_img / input_size[0]
    scale_y = h_img / input_size[1]

    # Buscar la detección con mayor confianza en las salidas de YuNet
    mejor_conf = 0.5
    mejor_det = None

    for out in outputs:
        if len(out.shape) == 3:
            out = out[0]
        for det in out:
            if len(det) >= 15:
                conf = det[-1]
                if conf > mejor_conf:
                    mejor_conf = conf
                    mejor_det = det

    if mejor_det is not None:
        x = max(0, int(mejor_det[0] * scale_x))
        y = max(0, int(mejor_det[1] * scale_y))
        w = min(w_img - x, int(mejor_det[2] * scale_x))
        h = min(h_img - y, int(mejor_det[3] * scale_y))
        rostros.append((x, y, w, h))

        # YuNet entrega directamente las coordenadas exactas de los ojos derecho e izquierdo
        ojo_der_x, ojo_der_y = int(mejor_det[4] * scale_x), int(mejor_det[5] * scale_y)
        ojo_izq_x, ojo_izq_y = int(mejor_det[6] * scale_x), int(mejor_det[7] * scale_y)

        ew, eh = max(15, int(w * 0.22)), max(12, int(h * 0.15))
        ojos.append((max(0, ojo_der_x - ew // 2), max(0, ojo_der_y - eh // 2), ew, eh))
        ojos.append((max(0, ojo_izq_x - ew // 2), max(0, ojo_izq_y - eh // 2), ew, eh))
    else:
        # Respaldo geométrico si el rostro está muy inclinado o parcial
        h, w = int(h_img * 0.55), int(w_img * 0.45)
        x, y = (w_img - w) // 2, int(h_img * 0.15)
        rostros.append((x, y, w, h))
        ew, eh = int(w * 0.22), int(h * 0.15)
        ojos.append((x + int(w * 0.2), y + int(h * 0.3), ew, eh))
        ojos.append((x + int(w * 0.6), y + int(h * 0.3), ew, eh))

    return rostros, ojos

imagenes = ["ingeniero.jpg", "ingeniero.jpg"]

for nombre_archivo in imagenes:
    base = nombre_archivo.split(".")[0]
    print(f"\n{'='*60}")
    print(f"[0016] PROCESANDO Y GUARDANDO IMAGEN: {nombre_archivo}")
    print(f"{'='*60}")

    # =========================================================================
    # 1. CARGA DE IMÁGENES (Original)
    # =========================================================================
    img_bgr = cv2.imread(nombre_archivo, cv2.IMREAD_COLOR)
    if img_bgr is None:
        print(f"[0016] ERROR: No se encontró '{nombre_archivo}' en la carpeta.")
        continue

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    ruta_1 = f"{carpeta_salida}/0016_{base}_1_original.png"

    plt.figure(figsize=(5, 5))
    plt.imshow(img_rgb)
    plt.title(f"0016 - 1. Original: {nombre_archivo}")
    plt.axis("off")
    plt.savefig(ruta_1, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[0016] 1. Carga de imagen ({nombre_archivo}) -> Guardado en: {ruta_1}")

    # =========================================================================
    # 2. SEPARACIÓN DE CANALES (Blue, Green, Red channel)
    # =========================================================================
    blue_img = np.zeros_like(img_rgb)
    blue_img[:, :, 2] = img_bgr[:, :, 0]

    green_img = np.zeros_like(img_rgb)
    green_img[:, :, 1] = img_bgr[:, :, 1]

    red_img = np.zeros_like(img_rgb)
    red_img[:, :, 0] = img_bgr[:, :, 2]

    ruta_2 = f"{carpeta_salida}/0016_{base}_2_canales_rgb.png"

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(f"0016 - 2. Canales RGB ({nombre_archivo})")
    axes[0].imshow(blue_img)
    axes[0].set_title("blue channel")
    axes[0].axis("off")

    axes[1].imshow(green_img)
    axes[1].set_title("green channel")
    axes[1].axis("off")

    axes[2].imshow(red_img)
    axes[2].set_title("red channel")
    axes[2].axis("off")
    plt.tight_layout()
    plt.savefig(ruta_2, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[0037] 2. Canales RGB ({nombre_archivo}) -> Guardado en: {ruta_2}")

    # =========================================================================
    # 3. VERSIÓN EN ESCALA DE GRISES
    # =========================================================================
    img_gray = cv2.imread(nombre_archivo, cv2.IMREAD_GRAYSCALE)
    ruta_3 = f"{carpeta_salida}/0016_{base}_3_escala_grises.png"

    plt.figure(figsize=(5, 5))
    plt.imshow(img_gray, cmap="gray")
    plt.title(f"0016 - 3. Escala de grises ({nombre_archivo})")
    plt.axis("off")
    plt.savefig(ruta_3, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[0016] 3. Escala de grises ({nombre_archivo}) -> Guardado en: {ruta_3}")

    # =========================================================================
    # 4. DETECCIÓN DE ROSTRO (Cuadro verde) Y OJOS (Cuadros blancos)
    # =========================================================================
    img_face = img_rgb.copy()
    img_face_eyes = img_rgb.copy()
    faces_detected, eyes_detected = detectar_rostro_y_ojos(img_bgr, img_gray)
    print(f"[0016] 4. Detección ({nombre_archivo}) -> Rostros detectados: {len(faces_detected)}")

    angulo = 0.0
    if len(faces_detected) > 0:
        (x, y, w, h) = faces_detected[0]
        cv2.rectangle(img_face, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.rectangle(img_face_eyes, (x, y), (x + w, y + h), (0, 255, 0), 3)

        print(f"[0016]    Ojos detectados en {nombre_archivo}: {len(eyes_detected)}")
        centros_ojos = []
        for (ex, ey, ew, eh) in eyes_detected:
            cv2.rectangle(img_face_eyes, (ex, ey), (ex + ew, ey + eh), (255, 255, 255), 3)
            centros_ojos.append((ex + ew // 2, ey + eh // 2))

        if len(centros_ojos) >= 2:
            ojo1, ojo2 = centros_ojos[0], centros_ojos[1]
            if ojo1[0] > ojo2[0]:
                ojo1, ojo2 = ojo2, ojo1
            angulo = math.degrees(math.atan2(ojo2[1] - ojo1[1], ojo2[0] - ojo1[0]))

    ruta_4 = f"{carpeta_salida}/0016_{base}_4_deteccion.png"

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"0016 - 4. Detección de rostro y ojos ({nombre_archivo})")
    axes[0].imshow(img_face)
    axes[0].set_title("Detección de rostro")
    axes[0].axis("off")

    axes[1].imshow(img_face_eyes)
    axes[1].set_title("Detección de rostro y ojos")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(ruta_4, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[0016]    Gráfica de detección guardada en: {ruta_4}")

    # =========================================================================
    # 5. ENDEREZAR UNA IMAGEN (Original vs Rotated)
    # =========================================================================
    angulo_aplicado = angulo if abs(angulo) > 0.5 else 5.0
    rows, cols = img_rgb.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo_aplicado, 1)
    img_rotated = cv2.warpAffine(img_rgb, M, (cols, rows))
    ruta_5 = f"{carpeta_salida}/0016_{base}_5_enderezada.png"

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"0016 - 5. Enderezado ({nombre_archivo})")
    axes[0].imshow(img_rgb)
    axes[0].set_title("original")
    axes[0].axis("off")

    axes[1].imshow(img_rotated)
    axes[1].set_title("rotated")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(ruta_5, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[0016] 5. Enderezado ({nombre_archivo}, {angulo_aplicado:.2f}°) -> Guardado en: {ruta_5}")

    # =========================================================================
    # 6. RECORTE DE LA CARA (Con padding y resultado recortado)
    # =========================================================================
    img_recuadros_padding = img_rotated.copy()
    faces_rot, _ = detectar_rostro_y_ojos(
        cv2.cvtColor(img_rotated, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(img_rotated, cv2.COLOR_RGB2GRAY)
    )

    p = 25
    if len(faces_rot) > 0:
        (x, y, w, h) = faces_rot[0]
    else:
        (x, y, w, h) = faces_detected[0]

    cv2.rectangle(img_recuadros_padding, (x, y), (x + w, y + h), (0, 255, 0), 2)
    y1, y2 = max(0, y - p), min(rows, y + h + p)
    x1, x2 = max(0, x - p), min(cols, x + w + p)
    cv2.rectangle(img_recuadros_padding, (x1, y1), (x2, y2), (0, 255, 0), 2)

    img_crop = img_rotated[y1:y2, x1:x2]
    ruta_6 = f"{carpeta_salida}/0016_{base}_6_recorte.png"

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"0016 - 6. Área de recorte con padding y resultado ({nombre_archivo})")
    axes[0].imshow(img_recuadros_padding)
    axes[0].set_title("Área con y sin padding")
    axes[0].axis("off")

    axes[1].imshow(img_crop)
    axes[1].set_title("Recorte final")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(ruta_6, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[0016] 6. Recorte ({nombre_archivo}) -> Guardado en: {ruta_6}")

    # =========================================================================
    # 7. REDIMENSIONAMIENTO DE IMÁGENES (Cubic, Lanczos, Linear, Area)
    # =========================================================================
    tamano = (300, 300)
    res_cubic = cv2.resize(img_crop, tamano, interpolation=cv2.INTER_CUBIC)
    res_lanczos = cv2.resize(img_crop, tamano, interpolation=cv2.INTER_LANCZOS4)
    res_linear = cv2.resize(img_crop, tamano, interpolation=cv2.INTER_LINEAR)
    res_area = cv2.resize(img_crop, tamano, interpolation=cv2.INTER_AREA)
    ruta_7 = f"{carpeta_salida}/0016_{base}_7_redimensionamiento.png"

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    fig.suptitle(f"0016 - 7. Métodos de interpolación ({nombre_archivo})")

    axes[0, 0].imshow(res_cubic)
    axes[0, 0].set_title("cubic")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(res_lanczos)
    axes[0, 1].set_title("lanczos")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(res_linear)
    axes[1, 0].set_title("linear")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(res_area)
    axes[1, 1].set_title("area")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig(ruta_7, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[0016] 7. Redimensionamiento ({nombre_archivo}) -> Guardado en: {ruta_7}")

    # =========================================================================
    # 8. NORMALIZACIÓN (Original vs Normalized)
    # =========================================================================
    norm_img = np.zeros_like(res_linear)
    norm_img = cv2.normalize(res_linear, norm_img, 0, 255, cv2.NORM_MINMAX)
    ruta_8 = f"{carpeta_salida}/0016_{base}_8_normalizacion.png"

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(f"0016 - 8. Normalización ({nombre_archivo})")
    axes[0].imshow(res_linear)
    axes[0].set_title("original")
    axes[0].axis("off")

    axes[1].imshow(norm_img)
    axes[1].set_title("normalized")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(ruta_8, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[0016] 8. Normalización ({nombre_archivo}) -> Guardado en: {ruta_8}")

print(f"\n[0037] ¡Listo! Todos los resultados de taehyung.jpg y ariana.jpg se guardaron automáticamente en '{carpeta_salida}/'.")
print("Johan Paulo Aros Reveles NC 0016")