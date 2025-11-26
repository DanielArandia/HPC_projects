"""
client.py
Cliente coordinador para el TSP distribuido.
- Lee ciudades desde cities.json (o lista embebida)
- Genera rutas (fuerza bruta si n<=8 por defecto, o heurística 2-opt para n>8)
- Envía rutas por HTTP POST a /calculate_distance del servicio calculator
- Paraleliza envíos con ThreadPoolExecutor
- Maneja timeouts, reintentos exponenciales simples
- Imprime y guarda la mejor ruta y su distancia en best_result.json
"""

import json
import itertools
import time
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple
import requests
from tqdm import tqdm
import random
import os

# ---- CONFIG ----
SERVICE_URL = "http://localhost:5000/calculate_distance"  # cambia si apuntas a manager: http://<MANAGER_IP>:5000
MAX_WORKERS = 40          # número de hilos concurrentes para enviar requests
REQUEST_TIMEOUT = 8       # segundos por request
MAX_RETRIES = 2           # reintentos por request (simple)
RETRY_BACKOFF = 1.5       # factor de backoff exponencial
BRUTE_FORCE_LIMIT = 8     # hasta cuántas ciudades usar fuerza bruta (n!)
SAVE_PATH = "best_result.json"

# ---- UTIL ----
def distance_of_path_local(path: List[Dict]) -> float:
    """Calcula localmente la distancia euclidiana de una ruta (útil para verificación)."""
    total = 0.0
    for i in range(len(path)-1):
        ax, ay = path[i]["x"], path[i]["y"]
        bx, by = path[i+1]["x"], path[i+1]["y"]
        total += math.hypot(ax-bx, ay-by)
    return total

# ---- HTTP CALL ----
session = requests.Session()
adapter = requests.adapters.HTTPAdapter(pool_maxsize=MAX_WORKERS)
session.mount("http://", adapter)
session.mount("https://", adapter)

def post_path_get_distance(path: List[Dict]) -> Tuple[float, List[str]]:
    """Envía una ruta al servicio y devuelve (distance, ids). Maneja reintentos simples."""
    payload = {"path": path}
    attempt = 0
    while attempt <= MAX_RETRIES:
        try:
            r = session.post(SERVICE_URL, json=payload, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            data = r.json()
            return float(data.get("total_distance", float("inf"))), [p["id"] for p in path]
        except Exception as e:
            attempt += 1
            if attempt > MAX_RETRIES:
                # si falla del todo, devuelve inf para que no se seleccione
                return float("inf"), [p["id"] for p in path]
            time.sleep(RETRY_BACKOFF ** attempt)

# ---- 2-OPT HEURISTIC (for larger n) ----
def two_opt(route: List[Dict]) -> List[Dict]:
    """Mejora una ruta usando 2-opt local search. Devuelve ruta mejorada (no cíclica: ruta simple)."""
    best = route[:]
    improved = True
    best_distance = distance_of_path_local(best)
    while improved:
        improved = False
        n = len(best)
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                new_route = best[:i] + best[i:j+1][::-1] + best[j+1:]
                new_dist = distance_of_path_local(new_route)
                if new_dist + 1e-9 < best_distance:
                    best = new_route
                    best_distance = new_dist
                    improved = True
                    break
            if improved:
                break
    return best

# ---- GENERADORES DE RUTAS ----
def generate_permutations(cities: List[Dict]):
    # fija la ciudad 0 como origen para evitar duplicados si quieres (opcional)
    # aquí generamos todas las permutaciones completas
    for perm in itertools.permutations(cities):
        yield list(perm)

def generate_sampled_routes(cities: List[Dict], samples: int = 5000):
    """Genera rutas aleatorias (útil para n grande; no garantiza óptimo)."""
    n = len(cities)
    idxs = list(range(n))
    for _ in range(samples):
        random.shuffle(idxs)
        yield [cities[i] for i in idxs]

# ---- MAIN LOGIC ----
def find_best_route(cities: List[Dict], mode: str = "auto", random_samples: int = 2000):
    """
    mode:
      - 'bruteforce' -> fuerza bruta (permuta todo) -> solo para n <= 8-9
      - '2opt' -> inicia con una ruta aleatoria y mejora con 2-opt
      - 'auto' -> decide según BRUTE_FORCE_LIMIT
    """
    n = len(cities)
    if mode == "auto":
        mode = "bruteforce" if n <= BRUTE_FORCE_LIMIT else "2opt"

    best_distance = float("inf")
    best_path_ids = None
    best_path = None

    # selecciona generador
    if mode == "bruteforce":
        routes_gen = generate_permutations(cities)
    elif mode == "2opt":
        # generamos varias rutas aleatorias, mejoramos con 2-opt y enviamos para medir
        routes_gen = (two_opt(route) for route in generate_sampled_routes(cities, samples=random_samples))
    else:
        raise ValueError("mode must be 'bruteforce' or '2opt' or 'auto'")

    # Envío paralelo: acumulo tareas y las proceso en batches para no sobrecargar la memoria
    batch_size = MAX_WORKERS * 20  # tamaño de batch ajustable
    batch = []
    total_sent = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = []
        for route in routes_gen:
            batch.append(route)
            if len(batch) >= batch_size:
                # enviar este batch
                for path in batch:
                    futures.append(ex.submit(post_path_get_distance, path))
                # esperar resultados de este batch (con tqdm para ver el progreso)
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Procesando batch"):
                    dist, ids = fut.result()
                    total_sent += 1
                    if dist < best_distance:
                        best_distance = dist
                        best_path_ids = ids
                        best_path = route
                        print(f"[MEJOR] {best_distance:.6f} -> {best_path_ids}")
                # limpiar
                batch = []
                futures = []

        # enviar remanente
        if batch:
            for path in batch:
                futures.append(ex.submit(post_path_get_distance, path))
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Procesando batch final"):
                dist, ids = fut.result()
                total_sent += 1
                if dist < best_distance:
                    best_distance = dist
                    best_path_ids = ids
                    best_path = route
                    print(f"[MEJOR] {best_distance:.6f} -> {best_path_ids}")

    print("TOTAL RUTAS CONSULTADAS:", total_sent)
    print("MEJOR RUTA:", best_path_ids)
    print("MEJOR DISTANCIA:", best_distance)

    # guarda resultado
    out = {
        "best_distance": best_distance,
        "best_path": best_path_ids
    }
    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    return out

# ---- ENTRYPOINT ----
def main():
    # carga ciudades
    here = os.path.dirname(__file__)
    cities_file = os.path.join(here, "cities.json")
    if os.path.exists(cities_file):
        with open(cities_file, "r", encoding="utf-8") as f:
            cities = json.load(f)
    else:
        # fallback: pequeño ejemplo
        cities = [
            {"id":"A","x":0.0,"y":0.0},
            {"id":"B","x":1.0,"y":0.0},
            {"id":"C","x":1.0,"y":1.0},
            {"id":"D","x":0.0,"y":1.0},
        ]

    start = time.time()
    result = find_best_route(cities, mode="auto", random_samples=2000)
    elapsed = time.time() - start
    print("Tiempo total (s):", elapsed)
    print("Resultado guardado en", SAVE_PATH)

if __name__ == "__main__":
    main()
