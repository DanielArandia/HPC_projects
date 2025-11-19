import numpy as np
import cv2
import math
import time
from multiprocessing import Process, shared_memory

# --- función de trabajo por proceso ---
def sobel_worker(shm_name_color, shm_name_gray, shm_name_result, shape_color, shape_gray, dtype_color, dtype_gray,
                 start, end, kernel_x, kernel_y):
    # Acceso a la memoria compartida
    shm_color = shared_memory.SharedMemory(name=shm_name_color)
    shm_gray = shared_memory.SharedMemory(name=shm_name_gray)
    shm_result = shared_memory.SharedMemory(name=shm_name_result)

    img_color = np.ndarray(shape_color, dtype=dtype_color, buffer=shm_color.buf)
    gray_img = np.ndarray(shape_gray, dtype=dtype_gray, buffer=shm_gray.buf)
    result = np.ndarray(shape_gray, dtype=np.float32, buffer=shm_result.buf)

    # 1️⃣ Escala de grises (para el rango de filas asignado)
    for i in range(start, end):
        gray_img[i] = np.dot(img_color[i, :, :3], [0.114, 0.587, 0.299])  # fórmula estándar de luminosidad

    # 2️⃣ Cálculo de Sobel (ignorando bordes)
    h, w = shape_gray
    for i in range(max(1, start), min(end, h - 1)):
        for j in range(1, w - 1):
            gx = np.sum(kernel_x * gray_img[i - 1:i + 2, j - 1:j + 2])
            gy = np.sum(kernel_y * gray_img[i - 1:i + 2, j - 1:j + 2])
            result[i, j] = math.sqrt(gx ** 2 + gy ** 2)

    shm_color.close()
    shm_gray.close()
    shm_result.close()


# --- main ---
if __name__ == "__main__":
    # 🔹 Cargar imagen
    img_color = cv2.imread("d1565b4a8cbeb463958ddf25ff5ce4ef.jpg")
    if img_color is None:
        raise FileNotFoundError("No se encontró la imagen 'd1565b4a8cbeb463958ddf25ff5ce4ef.jpg'")
    img_color = img_color.astype(np.float32)

    h, w, c = img_color.shape
    gray_shape = (h, w)

    # 🔹 Definir kernels Sobel
    kernel_x = np.array([[-1, 0, 1],
                         [-2, 0, 2],
                         [-1, 0, 1]], dtype=np.float32)

    kernel_y = np.array([[-1, -2, -1],
                         [0, 0, 0],
                         [1, 2, 1]], dtype=np.float32)

    # 🔹 Crear memorias compartidas
    shm_color = shared_memory.SharedMemory(create=True, size=img_color.nbytes)
    shm_gray = shared_memory.SharedMemory(create=True, size=h * w * np.float32().nbytes)
    shm_result = shared_memory.SharedMemory(create=True, size=h * w * np.float32().nbytes)

    shared_color = np.ndarray(img_color.shape, dtype=img_color.dtype, buffer=shm_color.buf)
    shared_gray = np.ndarray(gray_shape, dtype=np.float32, buffer=shm_gray.buf)
    shared_result = np.ndarray(gray_shape, dtype=np.float32, buffer=shm_result.buf)

    shared_color[:] = img_color[:]
    shared_gray[:] = 0
    shared_result[:] = 0

    # 🔹 Medición de tiempo total
    t_start = time.time()

    # 🔹 Paralelizar por filas
    N = 4  # número de procesos (ajustable)
    step = h // N
    processes = []

    for i in range(N):
        start = i * step
        end = (i + 1) * step if i < N - 1 else h
        p = Process(target=sobel_worker,
                    args=(shm_color.name, shm_gray.name, shm_result.name,
                          img_color.shape, gray_shape,
                          img_color.dtype, np.float32,
                          start, end, kernel_x, kernel_y))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    t_end = time.time()
    total_time = t_end - t_start
    print(f"\n⏱ Tiempo total de ejecución (paralelo): {total_time:.3f} segundos")

    # 🔹 Obtener resultado final
    result = np.ndarray(gray_shape, dtype=np.float32, buffer=shm_result.buf)
    result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 🔹 Mostrar
    cv2.imshow("Sobel Paralelo", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 🔹 Liberar memoria
    shm_color.close()
    shm_color.unlink()
    shm_gray.close()
    shm_gray.unlink()
    shm_result.close()
    shm_result.unlink()
