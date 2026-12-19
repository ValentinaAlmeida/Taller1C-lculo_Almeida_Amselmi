import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve, cg, gmres, svds


    
# implemente Gradientes Conjugados sobre el sistema de ecuaciones normales AT Ax = AT
# b, o use scipy.sparse.linalg.cg / gmres. Registre tiempo de CPU y
# residuo final.
from scipy.sparse import eye

from scipy.sparse import eye

def MetodoIterativo(alpha_red, gamma_b, eps_tol):
    m_calles = alpha_red.shape[1]
    sis_norm = (alpha_red.T @ alpha_red + 1e-8 * eye(m_calles, format="csr")).tocsr()
    lado_norm = alpha_red.T @ gamma_b.toarray().ravel()
    inicio = time.time()
    beta_flujo, info = cg(sis_norm, lado_norm, rtol=eps_tol)
    final = time.time()
    tiempo_cpu = final - inicio
    residuo = np.linalg.norm(alpha_red @ beta_flujo - gamma_b.toarray().ravel())
    print(f"Tiempo de CPU: {tiempo_cpu:.6f} segundos")
    print(f"Residuo ||kAx - bk2||: {residuo:.6f}")
    print("beta_flujo:", beta_flujo)
    return beta_flujo, tiempo_cpu, residuo

# resuelva con factorización dispersa (scipy.sparse.linalg.spsolve). Registre tiempo de CPU y residuo kAx − bk2.
def MetodoDirecto(alpha_red, gamma_b):
    m_calles = alpha_red.shape[1]
    sis_norm = (alpha_red.T @ alpha_red + 1e-8 * eye(m_calles, format="csr")).tocsr()
    lado_norm = alpha_red.T @ gamma_b.toarray().ravel()
    inicio = time.time()
    beta_flujo = spsolve(sis_norm, lado_norm)
    final = time.time()
    tiempo_cpu = final - inicio
    residuo = np.linalg.norm(alpha_red @ beta_flujo - gamma_b.toarray().ravel())
    print(f"Tiempo de CPU: {tiempo_cpu:.6f} segundos")
    print(f"Residuo ||kAx - bk2||: {residuo:.6f}")
    print("beta_flujo:", beta_flujo)
    return beta_flujo, tiempo_cpu, residuo

def ConsumoMBMatriz(alpha_red):
    delta_no= int(np.count_nonzero(alpha_red.data))
    mem_dispersa_mb = (
        (alpha_red.data.nbytes + alpha_red.indices.nbytes + alpha_red.indptr.nbytes) / (1024 ** 2)
    )
    total_elementos = alpha_red.shape[0] * alpha_red.shape[1]
    bytes_por_elemento = np.dtype(np.float64).itemsize  # equivale a 8 bytes
    mem_densa_mb = (total_elementos * bytes_por_elemento) / (1024 ** 2)
    porcentaje_no_nulos = (delta_no / total_elementos) * 100
    print(f"Memoria dispersa (CSR): {mem_dispersa_mb:.6f} MB")
    print(f"Memoria densa teórica:  {mem_densa_mb:.6f} MB")
    print(f"Elementos no nulos:       {delta_no} / {total_elementos} ({porcentaje_no_nulos:.4f}%)")

    # spy plot
    plt.figure(figsize=(7, 7))
    plt.spy(alpha_red, markersize=2)
    plt.title(f"Spy plot de alpha_red ({alpha_red.shape[0]}x{alpha_red.shape[1]}, no nulos: {porcentaje_no_nulos:.2f}%)")
    plt.xlabel("Índice de columna")
    plt.ylabel("Índice de fila")
    plt.tight_layout()
    plt.savefig("spy_alpha_red.png", dpi=300)
    plt.show()

def CrearMatrizSparce(k):
    # Construya A y b usando scipy.sparse (formato csr_matrix). Las fuentes y sumideros se
    # ubican en nodos de la frontera opuesta.

    alpha_red = lil_matrix((k * k, 2 * k * (k - 1)))
    calle_index = 0

    for i in range(k):
        for j in range(k):
            index = i * k + j  # cada fila un solo nodo, paso de i,j a la fila exacta del nodo
            if index + 1 < k * k:
                if j < k - 1:
                    alpha_red[index, calle_index] = 1
                    alpha_red[(i * k + j + 1), calle_index] = -1
                    calle_index += 1
                if i < k - 1:
                    alpha_red[index, calle_index] = -1
                    alpha_red[(i + 1) * k + j, calle_index] = 1
                    calle_index += 1

    alpha_red = alpha_red.tocsr()  # pasa a formato csr

    gamma_b = lil_matrix((k * k, 1))  # vector de fuentes y sumideros
    for i in range(k):
        for j in range(k):
            index = i * k + j
            if i == 0:
                gamma_b[index, 0] = 1
            elif i == k - 1:
                gamma_b[index, 0] = -1
    gamma_b = gamma_b.tocsr()  # pasa a formato csr

    ConsumoMBMatriz(alpha_red)
    MetodoDirecto(alpha_red, gamma_b)
    MetodoIterativo(alpha_red, gamma_b,1e-6)
    return alpha_red, gamma_b

#configure b tal que P bi 6= 0 (incompatible físicamente) y analice el comportamiento del solucionador.
def CrearMatrizIncompatible(k):
    alpha_red = lil_matrix((k * k, 2 * k * (k - 1)))
    calle_index = 0

    for i in range(k):
        for j in range(k):
            index = i * k + j  # cada fila un solo nodo, paso de i,j a la fila exacta del nodo
            if index + 1 < k * k:
                if j < k - 1:
                    alpha_red[index, calle_index] = 1
                    alpha_red[(i * k + j + 1), calle_index] = -1
                    calle_index += 1
                if i < k - 1:
                    alpha_red[index, calle_index] = -1
                    alpha_red[(i + 1) * k + j, calle_index] = 1
                    calle_index += 1

    alpha_red = alpha_red.tocsr()  # pasa a formato csr

    gamma_b = lil_matrix((k * k, 1))
    for j in range(k):
        gamma_b[j, 0] = 1.0
    gamma_b = gamma_b.tocsr()

    suma_neta = float(gamma_b.sum())
    print(f"Suma neta de gamma_b: {suma_neta} (sistema incompatible si != 0)")

    ConsumoMBMatriz(alpha_red)
    MetodoDirecto(alpha_red, gamma_b)
    MetodoIterativo(alpha_red, gamma_b,1e-6)
    return alpha_red, gamma_b

def main():
    k_prueba = 50

    print("el balanceado")
    CrearMatrizSparce(k_prueba)

    print("\n el no balanceado")
    CrearMatrizIncompatible(k_prueba)


if __name__ == "__main__":
    main()