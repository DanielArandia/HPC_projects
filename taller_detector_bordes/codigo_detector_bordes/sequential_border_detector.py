import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import time
import math

# ============================================================
#               CONFIGURACIÓN Y KERNELS SOBEL
# ============================================================

kernel_horizontal = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

kernel_vertical = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1]
], dtype=np.float32)

print("Kernel Horizontal:\n", kernel_horizontal)
print("\nKernel Vertical:\n", kernel_vertical)

# ============================================================
#               CARGA DE IMAGEN
# ============================================================

image_path = "d1565b4a8cbeb463958ddf25ff5ce4ef.jpg"

try:
    img = Image.open(image_path)
    image_matrix = np.array(img)
    print(f"\nImagen cargada correctamente: {image_path}")
    print("Tamaño:", image_matrix.shape)
except FileNotFoundError:
    raise FileNotFoundError(f"No se encontró la imagen en la ruta '{image_path}'")
except Exception as e:
    raise RuntimeError(f"Error al cargar la imagen: {e}")

# ============================================================
#               CONVERSIÓN A ESCALA DE GRISES
# ============================================================

height, width, channels = image_matrix.shape
gray_image_matrix = np.zeros((height, width), dtype=np.float32)

t_start = time.time()  # Inicia el cronómetro total

for i in range(height):
    for j in range(width):
        r, g, b = image_matrix[i, j]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        gray_image_matrix[i, j] = gray

print("\nConversión a escala de grises completada.")
print("Tamaño de la imagen en grises:", gray_image_matrix.shape)

# ============================================================
#               APLICACIÓN DE KERNELS SOBEL
# ============================================================

horizontal_edges = np.zeros((height, width), dtype=np.float32)
vertical_edges = np.zeros((height, width), dtype=np.float32)

for i in range(1, height - 1):
    for j in range(1, width - 1):
        region = gray_image_matrix[i - 1:i + 2, j - 1:j + 2]
        horizontal_edges[i, j] = np.sum(region * kernel_horizontal)
        vertical_edges[i, j] = np.sum(region * kernel_vertical)

print("Convolución con los kernels horizontal y vertical completada.")

# ============================================================
#               MAGNITUD DEL GRADIENTE (NORMA EUCLIDIANA)
# ============================================================

gradient_magnitude = np.zeros((height, width), dtype=np.float32)
for i in range(1, height - 1):
    for j in range(1, width - 1):
        gx = horizontal_edges[i, j]
        gy = vertical_edges[i, j]
        gradient_magnitude[i, j] = math.sqrt(gx**2 + gy**2)

t_end = time.time()  # Fin del cronómetro total

total_time = t_end - t_start
print(f"\n⏱ Tiempo total de ejecución (secuencial): {total_time:.3f} segundos")

# ============================================================
#               VISUALIZACIÓN DE RESULTADOS
# ============================================================

plt.figure(figsize=(10, 6))
plt.subplot(1, 3, 1)
plt.imshow(gray_image_matrix, cmap='gray')
plt.title("Escala de Grises")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(gradient_magnitude, cmap='gray')
plt.title("Bordes Sobel")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(image_matrix)
plt.title("Original")
plt.axis('off')

plt.tight_layout()
plt.show()

print("\nProcesamiento completado exitosamente.")
