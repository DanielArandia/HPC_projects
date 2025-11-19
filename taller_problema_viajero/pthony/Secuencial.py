#Metodo secuencial

import itertools
import math
import time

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
    # Regresar al punto inicial
    distancia_total += distancia(ciudades[ruta[-1]][1], ciudades[ruta[0]][1])
    return distancia_total

# ---------------------------------------------------------------
# Algoritmo SECUENCIAL de fuerza bruta para el TSP
# ---------------------------------------------------------------
def tsp_secuencial(ciudades):
    n = len(ciudades)
    mejor_distancia = float("inf")
    mejor_ruta = None

    # Fijamos la primera ciudad (Bogotá) para reducir simetrías
    ciudad_inicial = 0
    otras_ciudades = list(range(1, n))

    for perm in itertools.permutations(otras_ciudades):
        ruta = [ciudad_inicial] + list(perm)
        distancia_actual = longitud_ruta(ruta, ciudades)

        if distancia_actual < mejor_distancia:
            mejor_distancia = distancia_actual
            mejor_ruta = ruta

    return mejor_ruta, mejor_distancia

# ---------------------------------------------------------------
# Bloque principal para pruebas
# ---------------------------------------------------------------
if __name__ == "__main__":
    # Coordenadas aproximadas (latitud, longitud) en escala reducida
    # Nota: No se usan distancias geográficas reales, sólo proporciones.
    ciudades = [
        ("Bogotá", (4.71, -74.07)),
        ("Medellín", (6.25, -75.56)),
        ("Cali", (3.44, -76.52)),
        ("Barranquilla", (10.96, -74.80)),
        ("Bucaramanga", (7.13, -73.12)),
        ("Pereira", (4.81, -75.69)),
    ]

    print("=== TSP SECUENCIAL (Fuerza Bruta) ===")
    print("Ciudades consideradas:")
    for i, (nombre, coord) in enumerate(ciudades):
        print(f"{i}: {nombre} -> {coord}")

    inicio = time.perf_counter()
    mejor_ruta, mejor_distancia = tsp_secuencial(ciudades)
    fin = time.perf_counter()

    print("\nMejor ruta encontrada:")
    for i in mejor_ruta:
        print(f" - {ciudades[i][0]}")
    print(f"\nDistancia total aproximada: {mejor_distancia:.4f}")
    print(f"Tiempo de ejecución: {fin - inicio:.4f} segundos")



#---------------------------------------------------------------------------------------------

