# ===============================================================
# TALLER - PROCESAMIENTO PARALELO Y EL PROBLEMA DEL VIAJERO
# Modelo 2: Implementación PARALELA del TSP (Multiprocesamiento)
# ===============================================================
# Autor: [Tu Nombre]
# Descripción:
# Este programa implementa el TSP por fuerza bruta usando múltiples
# procesos. Compara el rendimiento con la versión secuencial y 
# calcula el speedup obtenido.
# ===============================================================

import itertools
import math
import time
import multiprocessing as mp

# ---------------------------------------------------------------
# Función para calcular la distancia euclidiana entre dos ciudades
# ---------------------------------------------------------------
def distancia(ciudad1, ciudad2):
    x1, y1 = ciudad1
    x2, y2 = ciudad2
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

# ---------------------------------------------------------------
# Calcula la distancia total de una ruta específica
# ---------------------------------------------------------------
def longitud_ruta(ruta, ciudades):
    distancia_total = 0
    for i in range(len(ruta) - 1):
        distancia_total += distancia(ciudades[ruta[i]][1], ciudades[ruta[i + 1]][1])
    distancia_total += distancia(ciudades[ruta[-1]][1], ciudades[ruta[0]][1])  # regreso al inicio
    return distancia_total

# ---------------------------------------------------------------
# Función auxiliar que evaluará un conjunto de rutas en paralelo
# ---------------------------------------------------------------
def evaluar_rutas(subrutas, ciudades):
    mejor_ruta = None
    mejor_dist = float("inf")
    for ruta in subrutas:
        dist = longitud_ruta(ruta, ciudades)
        if dist < mejor_dist:
            mejor_dist = dist
            mejor_ruta = ruta
    return mejor_ruta, mejor_dist

# ---------------------------------------------------------------
# Implementación PARALELA del TSP
# ---------------------------------------------------------------
def tsp_paralelo(ciudades, num_procesos=None):
    n = len(ciudades)
    ciudad_inicial = 0
    otras_ciudades = list(range(1, n))

    # Generamos todas las permutaciones posibles
    todas_rutas = [[ciudad_inicial] + list(perm) for perm in itertools.permutations(otras_ciudades)]

    # Determinar número de procesos a usar
    if num_procesos is None:
        num_procesos = mp.cpu_count()

    # Dividimos las rutas entre los procesos
    chunk_size = len(todas_rutas) // num_procesos
    subgrupos = [todas_rutas[i:i + chunk_size] for i in range(0, len(todas_rutas), chunk_size)]

    with mp.Pool(processes=num_procesos) as pool:
        resultados = pool.starmap(evaluar_rutas, [(sub, ciudades) for sub in subgrupos])

    # Consolidar los mejores resultados
    mejor_ruta, mejor_dist = min(resultados, key=lambda x: x[1])
    return mejor_ruta, mejor_dist

# ---------------------------------------------------------------
# Implementación SECUENCIAL (para comparar)
# ---------------------------------------------------------------
def tsp_secuencial(ciudades):
    n = len(ciudades)
    mejor_distancia = float("inf")
    mejor_ruta = None
    ciudad_inicial = 0
    otras_ciudades = list(range(1, n))

    for perm in itertools.permutations(otras_ciudades):
        ruta = [ciudad_inicial] + list(perm)
        dist = longitud_ruta(ruta, ciudades)
        if dist < mejor_distancia:
            mejor_distancia = dist
            mejor_ruta = ruta

    return mejor_ruta, mejor_distancia

# ---------------------------------------------------------------
# Bloque principal
# ---------------------------------------------------------------
if __name__ == "__main__":
    # Ciudades capitales de Colombia (coordenadas aproximadas)
    ciudades = [
        ("Bogotá", (4.71, -74.07)),
        ("Medellín", (6.25, -75.56)),
        ("Cali", (3.44, -76.52)),
        ("Barranquilla", (10.96, -74.80)),
        ("Bucaramanga", (7.13, -73.12)),
        ("Pereira", (4.81, -75.69))
    ]

    print("=== COMPARACIÓN: TSP SECUENCIAL vs PARALELO ===\n")
    print(f"Número de ciudades: {len(ciudades)}")
    print(f"Número de núcleos detectados: {mp.cpu_count()}\n")

    # ---- Secuencial ----
    inicio_seq = time.perf_counter()
    mejor_ruta_seq, mejor_dist_seq = tsp_secuencial(ciudades)
    fin_seq = time.perf_counter()
    tiempo_seq = fin_seq - inicio_seq

    # ---- Paralelo ----
    inicio_par = time.perf_counter()
    mejor_ruta_par, mejor_dist_par = tsp_paralelo(ciudades)
    fin_par = time.perf_counter()
    tiempo_par = fin_par - inicio_par

    # ---- Resultados ----
    print(">>> RESULTADOS SECUENCIAL <<<")
    print(f"Mejor ruta: {[ciudades[i][0] for i in mejor_ruta_seq]}")
    print(f"Distancia total: {mejor_dist_seq:.4f}")
    print(f"Tiempo: {tiempo_seq:.4f} s\n")

    print(">>> RESULTADOS PARALELO <<<")
    print(f"Mejor ruta: {[ciudades[i][0] for i in mejor_ruta_par]}")
    print(f"Distancia total: {mejor_dist_par:.4f}")
    print(f"Tiempo: {tiempo_par:.4f} s\n")

    # ---- Comparación final ----
    speedup = tiempo_seq / tiempo_par if tiempo_par > 0 else float("inf")
    print("=== COMPARACIÓN FINAL ===")
    print(f"Speedup obtenido: {speedup:.2f}x")

    if tiempo_par < tiempo_seq:
        print("✅ El modelo PARALELO fue más rápido.")
    else:
        print("⚠️ El modelo SECUENCIAL fue más eficiente en este caso (posible overhead del paralelismo).")
