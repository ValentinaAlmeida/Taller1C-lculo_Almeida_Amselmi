import time
import numpy as np


def construir_red(k):
    """
    Construye la matriz de incidencia densa alpha_red (N x m) de una grilla k x k.
    Convención: +1 si la calle ENTRA al nodo, -1 si SALE.
    Devuelve: A, lista de calles [(origen, destino), ...]
    """
    N = k * k
    m = 2 * k * (k - 1)
    A = np.zeros((N, m), dtype=np.float64)
    calles = []
    e = 0

    idx = lambda i, j: i * k + j  # índice del nodo (fila i, columna j)

    # Calles horizontales: izquierda -> derecha
    for i in range(k):
        for j in range(k - 1):
            u, v = idx(i, j), idx(i, j + 1)
            A[u, e] = -1.0   # sale de u
            A[v, e] = +1.0   # entra a v
            calles.append((u, v))
            e += 1

    # Calles verticales: de abajo hacia arriba (fila i+1 -> fila i)
    for i in range(k - 1):
        for j in range(k):
            u, v = idx(i + 1, j), idx(i, j)
            A[u, e] = -1.0
            A[v, e] = +1.0
            calles.append((u, v))
            e += 1

    assert e == m
    return A, calles


def construir_b(k):
    """Fuentes (b>0) en la fila superior, sumideros (b<0) en la fila inferior."""
    b = np.zeros(k * k, dtype=np.float64)
    b[0:k] = +1.0               # fila superior
    b[(k - 1) * k: k * k] = -1.0  # fila inferior
    return b


def resolver(k, imprimir_flujos=True):
    A, calles = construir_red(k)
    b = construir_b(k)
    N, m = A.shape

    # --- Resolver Ax = b (solución de mínima norma) y medir tiempo de CPU ---
    t0 = time.process_time()
    x, _, rango, _ = np.linalg.lstsq(A, b, rcond=None)
    t_cpu = time.process_time() - t0

    residuo = np.linalg.norm(A @ x - b, 2)
    mem_mb = A.nbytes / 1024**2

    print("=" * 70)
    print(f"k = {k}  |  N = {N} nodos  |  m = {m} calles  |  rango(A) = {rango}")
    print("=" * 70)

    if imprimir_flujos:
        for e, (u, v) in enumerate(calles):
            iu, ju = divmod(u, k)
            iv, jv = divmod(v, k)
            print(f"calle {e:5d}: ({iu:2d},{ju:2d}) -> ({iv:2d},{jv:2d})   x = {x[e]: .8f}")

    print("-" * 70)
    print(f"Tiempo de CPU (solución)   : {t_cpu:.3f} s")
    print(f"Memoria de la matriz A     : {mem_mb:.2f} MB ({A.shape[0]}x{A.shape[1]}, float64)")
    print(f"Norma del residuo ||Ax-b|| : {residuo:.3e}")
    print()

    return dict(k=k, N=N, m=m, t_cpu=t_cpu, mem_mb=mem_mb, residuo=residuo, x=x)


if __name__ == "__main__":
    resultados = []
    for k in (20, 30, 40, 50):
        resultados.append(resolver(k, imprimir_flujos=True))
        # Si quieres guardar los flujos en disco:
        # np.savetxt(f"flujo_k{k}.txt", resultados[-1]["x"])

    # Resumen final
    print("=" * 70)
    print("RESUMEN")
    print(f"{'k':>4} {'N':>6} {'m':>6} {'CPU (s)':>10} {'Mem A (MB)':>12} {'||Ax-b||':>12}")
    for r in resultados:
        print(f"{r['k']:>4} {r['N']:>6} {r['m']:>6} {r['t_cpu']:>10.3f} "
              f"{r['mem_mb']:>12.2f} {r['residuo']:>12.3e}")