import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve, cg, gmres, svds
from matplotlib.collections import LineCollection



# implemente Gradientes Conjugados sobre el sistema de ecuaciones normales AT Ax = AT
# b, o use scipy.sparse.linalg.cg / gmres. Registre tiempo de CPU y
# residuo final.
from scipy.sparse import eye

from scipy.sparse import eye

def MetodoIterativo(alpha_red, gamma_b, eps_tol):
    m_calles = alpha_red.shape[1]
    sis_norm = (alpha_red.T @ alpha_red + 1e-8 * eye(m_calles, format="csr")).tocsr()
    lado_norm = alpha_red.T @ gamma_b.toarray().ravel()
    inicio = time.process_time()
    beta_flujo, info = cg(sis_norm, lado_norm, rtol=eps_tol)
    final = time.process_time()
    tiempo_cpu = final - inicio
    residuo = np.linalg.norm(alpha_red @ beta_flujo - gamma_b.toarray().ravel())
    print(f"Tiempo de CPU: {tiempo_cpu:.6f} segundos")
    print(f"Residuo ||kAx - bk2||: {residuo:.6f}")
    #print("beta_flujo:", beta_flujo)
    return beta_flujo, tiempo_cpu, residuo

# resuelva con factorización dispersa (scipy.sparse.linalg.spsolve). Registre tiempo de CPU y residuo kAx − bk2.
def MetodoDirecto(alpha_red, gamma_b):
    m_calles = alpha_red.shape[1]
    sis_norm = (alpha_red.T @ alpha_red + 1e-8 * eye(m_calles, format="csr")).tocsr()
    lado_norm = alpha_red.T @ gamma_b.toarray().ravel()
    inicio = time.process_time()
    beta_flujo = spsolve(sis_norm, lado_norm)
    final = time.process_time()
    tiempo_cpu = final - inicio
    residuo = np.linalg.norm(alpha_red @ beta_flujo - gamma_b.toarray().ravel())
    print(f"Tiempo de CPU: {tiempo_cpu:.6f} segundos")
    print(f"Residuo ||kAx - bk2||: {residuo:.6f}")
    #print("beta_flujo:", beta_flujo)
    return beta_flujo, tiempo_cpu, residuo

def ConsumoMBMatriz(alpha_red):
    delta_no= int(np.count_nonzero(alpha_red.data))
    mem_dispersa_mb = (
        (alpha_red.data.nbytes + alpha_red.indices.nbytes + alpha_red.indptr.nbytes) / (1024 ** 2)
    )
    total_elementos = alpha_red.shape[0] * alpha_red.shape[1]
    bytes_por_elemento = np.dtype(np.float64).itemsize # equivale a 8 bytes
    mem_densa_mb = (total_elementos * bytes_por_elemento) / (1024 ** 2)
    porcentaje_no_nulos = (delta_no / total_elementos) * 100
    print(f"Memoria dispersa (CSR): {mem_dispersa_mb:.6f} MB")
    print(f"Memoria densa teórica: {mem_densa_mb:.6f} MB")
    print(f"Elementos no nulos: {delta_no} / {total_elementos} ({porcentaje_no_nulos:.4f}%)")

    # spy plot
    plt.figure(figsize=(7, 7))
    plt.spy(alpha_red, markersize=2)
    plt.title(f"Spy plot de alpha_red ({alpha_red.shape[0]}x{alpha_red.shape[1]}, no nulos: {porcentaje_no_nulos:.2f}%)")
    plt.xlabel("Índice de columna")
    plt.ylabel("Índice de fila")
    plt.tight_layout()
    plt.savefig("spy_alpha_red.png", dpi=300)
    #plt.show()
    plt.close()

def CrearMatrizSparce(k, eps_tol, completo=True):
    # Construya A y b usando scipy.sparse (formato csr_matrix). Las fuentes y sumideros se
    # ubican en nodos de la frontera opuesta.

    alpha_red = lil_matrix((k * k, 2 * k * (k - 1)))
    calle_index = 0

    for i in range(k):
        for j in range(k):
            index = i * k + j # cada fila un solo nodo, paso de i,j a la fila exacta del nodo
            if index + 1 < k * k:
                if j < k - 1:
                    alpha_red[index, calle_index] = 1
                    alpha_red[(i * k + j + 1), calle_index] = -1
                    calle_index += 1
                if i < k - 1:
                    alpha_red[index, calle_index] = -1
                    alpha_red[(i + 1) * k + j, calle_index] = 1
                    calle_index += 1

    alpha_red = alpha_red.tocsr() # pasa a formato csr

    gamma_b = lil_matrix((k * k, 1)) # vector de fuentes y sumideros
    for i in range(k):
        for j in range(k):
            index = i * k + j
            if i == 0:
                gamma_b[index, 0] = 1
            elif i == k - 1:
                gamma_b[index, 0] = -1
    gamma_b = gamma_b.tocsr() # pasa a formato csr

   
    print(f"\n=== k={k}, eps={eps_tol}, balanceado ===")
    if completo:
        ConsumoMBMatriz(alpha_red)
        beta_flujo, tiempo_dir, residuo_dir = MetodoDirecto(alpha_red, gamma_b)
        MapaCalor(beta_flujo,k,True, True)
    else:
        tiempo_dir, residuo_dir = None, None
    beta_flujo, tiempo_iter, residuo_iter = MetodoIterativo(alpha_red, gamma_b,eps_tol)
    if completo:
        MapaCalor(beta_flujo,k,False, True)
    
    return alpha_red, gamma_b, tiempo_dir, residuo_dir, tiempo_iter, residuo_iter

#configure b tal que P bi 6= 0 (incompatible físicamente) y analice el comportamiento del solucionador.
def CrearMatrizIncompatible(k, eps_tol, completo=True):
    alpha_red = lil_matrix((k * k, 2 * k * (k - 1)))
    calle_index = 0

    for i in range(k):
        for j in range(k):
            index = i * k + j # cada fila un solo nodo, paso de i,j a la fila exacta del nodo
            if index + 1 < k * k:
                if j < k - 1:
                    alpha_red[index, calle_index] = 1
                    alpha_red[(i * k + j + 1), calle_index] = -1
                    calle_index += 1
                if i < k - 1:
                    alpha_red[index, calle_index] = -1
                    alpha_red[(i + 1) * k + j, calle_index] = 1
                    calle_index += 1

    alpha_red = alpha_red.tocsr() # pasa a formato csr

    gamma_b = lil_matrix((k * k, 1))
    for j in range(k):
        gamma_b[j, 0] = 1.0
    gamma_b = gamma_b.tocsr()

    suma_neta = float(gamma_b.sum())
    print(f"Suma neta de gamma_b: {suma_neta} (sistema incompatible si != 0)")

    
    print(f"\n=== k={k}, eps={eps_tol}, incompatible ===")
    if completo:
        ConsumoMBMatriz(alpha_red)
        beta_flujo, tiempo_dir, residuo_dir = MetodoDirecto(alpha_red, gamma_b)
        MapaCalor(beta_flujo,k,True, False)
    else:
        tiempo_dir, residuo_dir = None, None
    beta_flujo, tiempo_iter, residuo_iter = MetodoIterativo(alpha_red, gamma_b,eps_tol)
    if completo:
        MapaCalor(beta_flujo,k,False, False)
    
    return alpha_red, gamma_b, tiempo_dir, residuo_dir, tiempo_iter, residuo_iter


def MapaCalor(beta_flujo, k, tipo, matrizT):
    #defino el titulo del grafico segun cual es el metodo que se uilizo

    if tipo==True and matrizT==False:
        titulo='Metodo Directo / Matriz Incompatible'
    elif tipo==False and matrizT==False:
        titulo='Metodo Iterativo / Matriz Incompatible'
    elif tipo==True and matrizT==True:
        titulo='Metodo Directo / Matriz Balanceada'
    elif tipo==False and matrizT==True:
        titulo='Metodo Iterativo / Matriz Balanceada'

    #ahora construyo los segmentos de las calles y lo que voy a necesitar para ver el grosor y lo necesario en el mapa de calor

    segmentos = []
    valores = []
    informacion = []
    calleAct = 0

    for i in range(k):
        for j in range(k):
            x, y = j, k-1-i
            #como valentina construyo primero la horizontal y luego la vertical, a la hora de reconstruir tambien lo hicimos asi :)
            if j< k-1: # hacemos las calles horizontales
                segmentos.append([(x,y),(x+1, y)]) #voy a meter en los segmentos la posicion actual en horizontal
                valores.append(abs(beta_flujo[calleAct])) #cuanto valia ese resultado, ya para comparar despues
                informacion.append((calleAct, i, j, "H")) #H para horizontal
                calleAct+=1 #cambio a la siguiente calle
            if i<k-1: #en este caso cae en las calles verticales
                segmentos.append([(x,y),(x, y-1)]) #voy a meter en los segmentos la posicion actual en vertical
                valores.append(abs(beta_flujo[calleAct])) #cuanto valia ese resultado, ya para comparar despues
                informacion.append((calleAct, i, j, "V")) #V para vertical
                calleAct+=1 #cambio a la siguiente calle
    
    #Ahora si, empiezo a usar las funciones de matplotlib para graficar

    valores= np.array(valores)
    valor_maximo= np.max(valores)
    if valor_maximo<=0:
        valor_maximo= 1.0
    grosor = 1.5 + 4.5 * (valores/valor_maximo)

    fig, ax= plt.subplots(figsize=(5, 5))
    #defino el formato de las líneas
    lineas= LineCollection(
        segmentos,
        cmap="inferno",
        norm=plt.Normalize(0, valor_maximo),
        linewidths=grosor,
        array=valores,
    )
    ax.add_collection(lineas)

    xs= [j for i in range(k) for j in range(k)] 
    xy= [k-1-i for i in range(k) for j in range(k)] 

    ax.scatter(xs,xy, s=4, c="white", zorder=3)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_title(titulo, fontsize=16, pad=12)

    cbar=plt.colorbar(lineas, ax=ax, shrink=0.8)
    cbar.set_label("Flujo absoluto por calle", fontsize=11)

    plt.tight_layout()
    #Dependiendo del gráfico que este haciendo, por cada corrida sobreescribo el archivo y le pongo nombre, para tenerlo guardado para el informe
    #Sobreescribo para no gastar más memoria en tener todas las copias del gráfico al probar
    if tipo==True and matrizT==False:
        plt.savefig(f"mapaCalorDirectoIncompatible_k{k}.png", dpi=300, bbox_inches="tight")
    elif tipo==False and matrizT==False:
        plt.savefig(f"mapaCalorIterativoIncompatible_k{k}.png", dpi=300, bbox_inches="tight")
    elif tipo==True and matrizT==True:
        plt.savefig(f"mapaCalorDirectoBalanceado_k{k}.png", dpi=300, bbox_inches="tight")
    elif tipo==False and matrizT==True:
        plt.savefig(f"mapaCalorIterativoBalanceado_k{k}.png", dpi=300, bbox_inches="tight")

    #plt.show()
    plt.close(fig)
    #Muestro la información adicional al gráfico para el informe
    print(f"{titulo} - max={valor_maximo:.4f}")
    print("Presentando Top 10 de las calles mas congestionadas en el ejercicio: ")
    orden = np.argsort(valores)[::-1]
    for idx in orden[:10]:
        calle, i, j, orient = informacion[idx]
        print(f"calle {calle} ({i},{j},{orient}): |x|={valores[idx]:.4f}")

    return valores, informacion

def Condicionamiento(alpha_red):
    #primero se tienen que sacar los valores singulares maximo y mínimo como dice la formula
    sigmaMin=svds(alpha_red, k=1, which='SM', return_singular_vectors=False)[0]
    sigmaMax=svds(alpha_red, k=1, which='LM', return_singular_vectors=False)[0]

    #aplico la formula
    kappa= sigmaMax/sigmaMin
    #Imprimo los resultados finales
    print(f"Resultados del condicionamiento:")
    print(f"Sigma Maximo es igual a: {sigmaMax:.6f}")
    print(f"Sigma Minimo es igual a: {sigmaMin:.6e}")
    print(f"El Kappa(alpha_red) es igual a: {kappa:.6e}")
    return kappa


def ProbarRuido(gamma_b, alpha_red):
    #Primero agarro y hago la llamada sin ruido
    beta_nuevo, _, residuo_nuevo= MetodoDirecto(alpha_red, gamma_b)

    #Hacemos los cálculos del nuevo gamma_b al aplicarle el ruido
    b= gamma_b.toarray().ravel()
    sigma=1e-2 * np.linalg.norm(b,np.inf)
    np.random.seed(1508)
    eta=np.random.normal(0, sigma, size=b.shape)
    gamma_b_conRuido= csr_matrix((b+eta).reshape(-1,1))

    #Hago los cálculos con el nuevo gamma_b con ruido
    beta_nuevo_ruido, _, _= MetodoDirecto(alpha_red, gamma_b_conRuido)
    #Ahora se calcula el cambio usando el error relativo y el residuo
    cambio=(np.linalg.norm(beta_nuevo_ruido-beta_nuevo)/np.linalg.norm(beta_nuevo))
    residuo_r= np.linalg.norm(alpha_red @ beta_nuevo_ruido - b)

    #Se hacen las impresiones de los resultados

    print(f"Resultados Sección 3.2: ")
    print(f"Sigma: {sigma:.6f}")
    print(f"Cambio relativo de beta_flujo: {cambio:.6f}")
    print(f"Residuo sin ruido: {residuo_nuevo:.6e}")
    print(f"Residuo con ruido: {residuo_r:.6f}")

    return cambio, residuo_r

def SinNegativos(gamma_b, alpha_red):
    #Primero calculo el beta y el residuo original
    beta_flujo, _, residuo_antes= MetodoDirecto(alpha_red, gamma_b)
    beta_sinNegativos=np.maximum(0, beta_flujo) #me quedo solo con los positivos, si es negativo pongo 0
    b= gamma_b.toarray().ravel()
    residuo_sinNegativos=np.linalg.norm(alpha_red @ beta_sinNegativos - b)

    #Después imprimo los resultados

    print(f"Resultados Sección 3.3: ")
    print(f"Calles que tienen flujo negativo: {np.sum(beta_flujo<0)} calles de {beta_flujo.size}")
    print(f"Residuo con negativos: {residuo_antes:.6e}")
    print(f"Residuo sin negativos: {residuo_sinNegativos:.6f}")

    return residuo_sinNegativos

def CasoBorde1():
    #Primer caso borde, aumento el k a 100 para ver como crece el k(A)
    print(f"Caso borde nro 1: Cuando K=100")
    alpha_red, gamma_b, _, _, _, residuo= CrearMatrizSparce(100, 1e-6, completo=False)
    #Calculo el residuo condicionado
    Condicionamiento(alpha_red)
    print(f"El residuo de k=100 es: {residuo:.6e}")

def CasoBorde2(alpha_red, gamma_b):
    #Ahora voy con el caso borde donde el nodo está aislado
    print(f"Caso borde nro 2: Cuando el nodo es aislado")
    #Esta funcion me ayuda a modificar la fila
    alpha_red_aislada= alpha_red.tolil()
    #Le quito las calles al nodo 0
    alpha_red_aislada[0, :]=0

    alpha_red_aislada= alpha_red_aislada.tocsr()
    #Busco las filas que quedan en cero
    ceros=np.where(np.diff(alpha_red_aislada.indptr)==0)[0]

    print(f"Nodos aislados: {ceros}")

    beta_flujo, _, residuo= MetodoDirecto(alpha_red_aislada, gamma_b)
    print(f"Residuo en el nodo aislado: {residuo:.6f}")

def main():
    k_prueba = [20,30,40,50] #porque si le saco la raiz a los k*k me da esto
    eps_tol = [1e-6, 1e-10]
    N=[]
    tiempos_directo = []
    residuos_directo = []
    tiempos_iterativo6 = []
    residuos_iterativo6= []
    tiempos_iterativo10 = []
    residuos_iterativo10= []
    

    for k in k_prueba:

        alpha_red, gamma_b, t_dir, r_dir, t_iter, r_iter = CrearMatrizSparce(k, eps_tol[0])
        N.append(k*k)
        tiempos_directo.append(t_dir)
        residuos_directo.append(r_dir)
        tiempos_iterativo6.append(t_iter)
        residuos_iterativo6.append(r_iter)
        

        
        alpha_red, gamma_b, _, _, t_iter, r_iter = CrearMatrizSparce(k, eps_tol[1], completo=False)
        tiempos_iterativo10.append(t_iter)
        residuos_iterativo10.append(r_iter)

        CrearMatrizIncompatible(k,eps_tol[0])
        
        CrearMatrizIncompatible(k,eps_tol[1], completo=False)

    Condicionamiento(alpha_red)
    ProbarRuido(gamma_b, alpha_red)
    SinNegativos(gamma_b, alpha_red)

    CasoBorde1()
    CasoBorde2(alpha_red, gamma_b)

    plt.figure()
    plt.loglog(N, tiempos_directo, marker="o", label="Grafica Metodo Directo")
    plt.loglog(N, tiempos_iterativo6, marker="o", label="Metodo Iterativo con eps=1e-6")
    plt.loglog(N, tiempos_iterativo10, marker="o", label="Metodo Iterativo con eps=1e-10")
    plt.xlabel("N")
    plt.ylabel("Tiempo de CPU (en s)")
    plt.legend()
    plt.grid(True, which="both")
    plt.savefig("escala_tiempo.png", dpi=300, bbox_inches="tight")
    plt.show()

    plt.figure()
    plt.loglog(N, residuos_directo, marker="o", label="Grafica Metodo Directo")
    plt.loglog(N, residuos_iterativo6, marker="o", label="Metodo Iterativo con eps=1e-6")
    plt.loglog(N, residuos_iterativo10, marker="o", label="Metodo Iterativo con eps=1e-10")
    plt.xlabel("Numero de nodos N")
    plt.ylabel("Residuo ||Ax - b||_2")
    plt.legend()
    plt.grid(True, which="both")
    plt.savefig("escala_residuo.png", dpi=300, bbox_inches="tight")
    plt.show()



if __name__ == "__main__":
    main()