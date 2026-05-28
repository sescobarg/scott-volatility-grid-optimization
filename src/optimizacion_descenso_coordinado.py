"""
================================================================================
OPTIMIZACIÓN NO LINEAL DISCRETA — DESCENSO COORDINADO CON BÚSQUEDA BINARIA
Esquema explícito de diferencias finitas para el modelo de Scott (1987)
================================================================================

PROBLEMA DE OPTIMIZACIÓN:
  min_{Nt, Ns, Nv ∈ ℕ}  Nt · Ns · Nv

  sujeto a:
    |F_Δ(0,S₀,V₀) − F_ref(0,S₀,V₀)| ≤ ε        (precisión)
    Δt ≤ 1/(Vmax·Ns² + δ²·Nv/ΔV)               (estabilidad, Lema 5.1)
    F^n_{i,j} ≥ 0  ∀n,i,j                        (positividad)
    Δt = T/Nt,  ΔS = Smax/Ns,  ΔV = Vmax/Nv
    Nt, Ns, Nv ∈ ℕ

REDUCCIÓN CLAVE (justifica el descenso coordinado en 2 variables):
  La estabilidad impone Nt ≥ T·(Vmax·Ns² + δ²·Nv²/Vmax).
  Tomando Nt = Nt_min(Ns,Nv) = ⌈T·(Vmax·Ns² + δ²·Nv²/Vmax)⌉
  el problema pasa de 3 a 2 variables enteras:

    min_{Ns,Nv ∈ ℕ}  Nt_min(Ns,Nv) · Ns · Nv   s.a. error ≤ ε

MÉTODO: Descenso Coordinado con búsqueda binaria por coordenada.
  La monotonía del error (finer grid → smaller error) permite usar bisección
  para encontrar el Ns mínimo (Nv fijo) y el Nv mínimo (Ns fijo) en cada iteración.

REFERENCIA:
  Marín-Sánchez et al. (2025). "Valuation of European call options for the
  Scott's stochastic volatility model: An explicit finite difference scheme."
  Mathematics and Computers in Simulation, 236, 411–425.
================================================================================
"""

# ==============================================================================
# IMPORTACIONES
# ==============================================================================
import numpy as np                          # operaciones vectorizadas sobre arrays
import matplotlib.pyplot as plt             # visualización
from mpl_toolkits.mplot3d import Axes3D     # superficie 3D
import time                                 # medir tiempo de ejecución
import warnings
from dataclasses import dataclass, field    # clase de parámetros con inicialización automática
from typing import Tuple, Dict

warnings.filterwarnings('ignore')

# ==============================================================================
# SECCIÓN 1: PARÁMETROS DEL MODELO DE SCOTT
# ==============================================================================
#
# El modelo de Scott (1987) bajo la medida de riesgo neutro Q* es:
#
#   dS_t = r·S_t dt + √V_t · S_t dB^(1)_t              (precio del activo)
#   dV_t = κ*[θ* − (√V_t − η*)²] dt + δ·√V_t dB^(2)_t  (varianza estocástica)
#
# con corr(dB^(1), dB^(2)) = ρ.
#
# Los parámetros κ*, η*, θ* bajo Q* se obtienen aplicando el Teorema de
# Cameron-Martin-Girsanov con precio de mercado del riesgo Λ(S,V,t) = λV_t.
# Al igualar el drift de dV_t con la forma funcional κ*[θ*−(√V−η*)²]:
#
#   Drift original − Λ: κ[θ−(√V−η)²] − λV
#   Expandido:          κθ − κη² − (κ+λ)V + 2κη√V
#
#   Igualando con κ*[θ*−(√V−η*)²] = κ*θ* − κ*(V − 2η*√V + η*²):
#     coef. V:    κ* = κ + λ
#     coef. √V:   2κ*η* = 2κη  →  η* = κη/(κ+λ)
#     constante:  κ*θ* − κ*η*² = κθ − κη²  →  θ* = κθ/(κ+λ) − κλη²/(κ+λ)²

@dataclass
class ScottParams:
    """
    Parámetros del modelo de Scott y de la opción europea call.
    Valores por defecto: Tabla 1 del paper (T=0.5, K=80).
    """
    # ---- Parámetros del proceso bajo P ----
    r:     float = 0.05    # tasa libre de riesgo
    delta: float = 0.05    # δ: coeficiente de difusión de la varianza
    kappa: float = 1.98    # κ: velocidad de reversión a la media
    eta:   float = 0.05    # η: nivel de reversión a la media de √V
    theta: float = 0.0101  # θ: varianza de largo plazo
    lam:   float = 0.02    # λ: precio de mercado del riesgo
    rho:   float = 0.7     # ρ: correlación entre los dos brownianos

    # ---- Parámetros de la opción ----
    K: float = 80.0   # precio de ejercicio (strike)
    T: float = 0.25    # madurez en años

    # ---- Estado inicial ----
    S0: float = 100.0  # precio inicial del subyacente
    V0: float = 0.02   # varianza inicial

    # ---- Fronteras artificiales del dominio computacional ----
    # Kangro & Nicolaides (2000): Smax ≈ 2K para minimizar error de truncamiento
    S_max: float = 200.0
    V_max: float = 0.16

    # ---- Parámetros ajustados bajo Q* (calculados automáticamente) ----
    kappa_star: float = field(init=False)
    eta_star:   float = field(init=False)
    theta_star: float = field(init=False)

    def __post_init__(self):
        """Deriva κ*, η*, θ* bajo la medida de riesgo neutro Q*."""
        self.kappa_star = self.kappa + self.lam
        self.eta_star   = self.eta * self.kappa / self.kappa_star
        # De igualar coeficientes del drift: θ* = κθ/(κ+λ) − κλη²/(κ+λ)²
        self.theta_star = (
            self.kappa * self.theta / self.kappa_star
            - self.kappa * self.lam * self.eta**2 / self.kappa_star**2
        )

    def mostrar(self):
        """Imprime los parámetros en pantalla."""
        print("=" * 65)
        print("PARÁMETROS DEL MODELO DE SCOTT")
        print("=" * 65)
        print(f"  r={self.r}  δ={self.delta}  κ={self.kappa}  η={self.eta}")
        print(f"  θ={self.theta}  λ={self.lam}  ρ={self.rho}")
        print(f"  K={self.K}  T={self.T}  S₀={self.S0}  V₀={self.V0}")
        print(f"  S_max={self.S_max}  V_max={self.V_max}")
        print(f"\nParámetros bajo Q*:")
        print(f"  κ* = {self.kappa_star:.6f}")
        print(f"  η* = {self.eta_star:.6f}")
        print(f"  θ* = {self.theta_star:.6f}")
        print("=" * 65)


# ==============================================================================
# SECCIÓN 2: CONDICIÓN DE ESTABILIDAD Y VERIFICACIÓN DEL LEMA 5.1
# ==============================================================================
#
# Del coeficiente central del esquema (ec. 20 del paper):
#   e_{i,j} = 1 − Δt·(jΔV·i² + δ²j/ΔV)
#
# Para que e_{i,j} ≥ 0 (condición de positividad/estabilidad) se necesita:
#   Δt ≤ 1/(jΔV·i² + δ²j/ΔV)  para todo i,j.
# El peor caso es i=Ns, j=Nv:
#   Δt ≤ 1/(Vmax·Ns² + δ²·Nv/ΔV) = 1/(Vmax·Ns² + δ²·Nv²/Vmax)
#
# Como Δt = T/Nt, esto impone:
#   Nt ≥ T·(Vmax·Ns² + δ²·Nv²/Vmax)  ← RESTRICCIÓN ACTIVA
#
# CONSECUENCIA PARA LA OPTIMIZACIÓN:
#   Siempre tomamos Nt = Nt_min(Ns,Nv) para minimizar el costo.
#   Esto convierte el problema de 3 variables en uno de 2 variables.

def calcular_Nt_min(Ns: int, Nv: int, p: ScottParams) -> int:
    """
    Calcula el número mínimo de pasos temporales para estabilidad.

    Derivación:
      Δt = T/Nt ≤ 1/(Vmax·Ns² + δ²·Nv²/Vmax)
      ⟹  Nt ≥ T·(Vmax·Ns² + δ²·Nv²/Vmax)

    Interpretación de cada término:
      Vmax·Ns²: restricción por la difusión en S (máximo en i=Ns, j=Nv)
      δ²·Nv²/Vmax: restricción por la difusión en V (máximo en j=Nv)

    Args:
        Ns, Nv: subintervalos en S y V respectivamente
        p: parámetros del modelo

    Returns:
        Nt_min: mínimo entero que satisface la condición de estabilidad
    """
    # Contribución de la difusión en S: término VS²/2 · ∂²F/∂S²
    # Al discretizar con diferencias centradas: máximo es Vmax·Ns²
    contrib_S = p.V_max * Ns**2

    # Contribución de la difusión en V: término δ²V/2 · ∂²F/∂V²
    # Al discretizar: δ²·(Nv/Vmax)²·Vmax = δ²·Nv²/Vmax
    contrib_V = (p.delta**2 / p.V_max) * Nv**2

    return max(1, int(np.ceil(p.T * (contrib_S + contrib_V))))


def verificar_lema51(Ns: int, Nv: int, p: ScottParams) -> Tuple[bool, str]:
    """
    Verifica TODAS las hipótesis del Lema 5.1 del paper.

    Condiciones ADICIONALES (más allá de la condición de Δt):
      (C1) Ns ≥ Nv
           Garantiza que los coeficientes b_{i,j} y h_{i,j} sean no negativos.
      (C2) Vmax ≥ max(ρδ/4, r/  )
           Garantiza que a_{i,j} y h_{i,j} estén acotados en [0,1].
      (C3) ΔV ≤ δ²·Vmax / (κ*·[(√Vmax−η*)² − θ*])
           Garantiza que f_{i,j} y |d_{i,j}| estén en [0,1].

    Returns:
        (bool, mensaje): True si se satisfacen todas las condiciones
    """
    dV = p.V_max / Nv

    # (C1): La malla en S debe ser al menos tan fina como en V
    if Ns < Nv:
        return False, f"Falla C1: Ns={Ns} < Nv={Nv} (requiere Ns ≥ Nv)"

    # (C2): El dominio en V debe ser suficientemente grande
    vmax_requerido = max(p.rho * p.delta / 4.0, p.r / Nv)
    if p.V_max < vmax_requerido:
        return False, f"Falla C2: Vmax={p.V_max} < {vmax_requerido:.4f}"

    # (C3): El paso ΔV no puede exceder cierto umbral
    # El discriminante (√Vmax − η*)² − θ* debe ser positivo
    discriminante = (np.sqrt(p.V_max) - p.eta_star)**2 - p.theta_star
    if discriminante <= 0:
        return False, f"Falla C3: discriminante = {discriminante:.6f} ≤ 0"

    dV_max_permitido = p.delta**2 * p.V_max / (p.kappa_star * discriminante)
    if dV > dV_max_permitido:
        return False, (f"Falla C3: ΔV={dV:.6f} > ΔV_max permitido={dV_max_permitido:.6f}")

    return True, "Lema 5.1: todas las condiciones satisfechas"


# ==============================================================================
# SECCIÓN 3: ESQUEMA EXPLÍCITO DE DIFERENCIAS FINITAS
# ==============================================================================
#
# La EDP del modelo de Scott (ec. 13 del paper):
#   rF = ∂F/∂t + rS·∂F/∂S + κ*[θ*−(√V−η*)²]·∂F/∂V
#        + (VS²/2)·∂²F/∂S² + (δ²V/2)·∂²F/∂V² + ρδVS·∂²F/∂S∂V
#
# Se discretiza con diferencias CENTRADAS en espacio (2° orden: O(ΔS², ΔV²))
# y diferencias HACIA ADELANTE en tiempo (1° orden: O(Δt)).
# El esquema resultante (ec. 19) para nodos interiores:
#
#   F^n_{i,j} = q · (
#       a·F^{n+1}_{i-1,j-1} + b·F^{n+1}_{i-1,j} − a·F^{n+1}_{i-1,j+1}   ← i-1
#     + d·F^{n+1}_{i,j-1}   + e·F^{n+1}_{i,j}   + f·F^{n+1}_{i,j+1}      ← i
#     − a·F^{n+1}_{i+1,j-1} + h·F^{n+1}_{i+1,j} + a·F^{n+1}_{i+1,j+1}   ← i+1
#   )   donde q = 1/(rΔt+1)
#
# Coeficientes (ec. 20), todos arrays de shape (Ns+1, Nv+1):
#   a = m = Δt·ρδij/4                                (término cruzado)
#   c = g = −a                                        (simetría antisimétrica)
#   b = Δt·(jΔV·i²/2 − ir/2)                        (difusión+advección S, lado −)
#   h = Δt·(ir/2 + jΔV·i²/2)                        (difusión+advección S, lado +)
#   d = Δt·(δ²j/(2ΔV) − κ*[θ*−(√jΔV−η*)²]/(2ΔV))  (difusión+advección V, lado −)
#   f = Δt·(κ*[θ*−(√jΔV−η*)²]/(2ΔV) + δ²j/(2ΔV))  (difusión+advección V, lado +)
#   e = 1 − Δt·(jΔV·i² + δ²j/ΔV)                   (nodo central)

def construir_coeficientes(
    Ns: int, Nv: int,
    dS: float, dV: float, dt: float,
    p: ScottParams
) -> Tuple[np.ndarray, ...]:
    """
    Construye los arrays de coeficientes del esquema explícito (ec. 20 del paper).

    Solo se devuelven 6 arrays independientes (A, B, D, E, FC, H).
    Los otros tres se obtienen por simetría: c=g=−a, m=a.
    Todos tienen shape (Ns+1, Nv+1).

    Construcción de las mallas de índices:
      i_arr[i, j] = i  (índice en S: de 0 a Ns)
      j_arr[i, j] = j  (índice en V: de 0 a Nv)

    Args:
        Ns, Nv:   número de subintervalos en S y V
        dS, dV:   pasos de la malla espacial
        dt:       paso temporal
        p:        parámetros del modelo

    Returns:
        (A, B, D, E, FC, H): arrays de coeficientes, shape (Ns+1, Nv+1)
    """
    # Mallas de índices (broadcasting de numpy: columna × fila)
    i_arr = np.arange(Ns + 1, dtype=float)[:, np.newaxis] * np.ones(Nv + 1)
    j_arr = np.ones(Ns + 1)[:, np.newaxis] * np.arange(Nv + 1, dtype=float)

    # Valor de la varianza en cada nodo: V_j = j·ΔV
    V_j = j_arr * dV

    # √V_j: con salvaguarda en j=0 para evitar sqrt(negativo) por redondeo
    sqrt_Vj = np.sqrt(np.maximum(V_j, 0.0))

    # Término de reversión a la media bajo Q*:
    # μ_V(j) = κ*·[θ* − (√(jΔV) − η*)²]
    # Este término aparece en la advección de la EDP en la dirección V.
    mu_V = p.kappa_star * (p.theta_star - (sqrt_Vj - p.eta_star)**2)

    # ---- A = M (coeficiente del término cruzado ∂²F/∂S∂V) ----
    # Origen: ρδVS·∂²F/∂S∂V ≈ ρδ·(jΔV)·(iΔS)/(4ΔSΔV)·Δt = ρδij/4·Δt
    # Es el único coeficiente que acopla la difusión en S y en V.
    A = dt * p.rho * p.delta * i_arr * j_arr / 4.0

    # ---- B (difusión en S, lado izquierdo en i) ----
    # Origen: [VS²/2·(1/ΔS²) − rS/2·(1/ΔS)]·Δt en el nodo (i,j)
    #       = [jΔV·(iΔS)²/(2ΔS²) − r·(iΔS)/(2ΔS)]·Δt
    #       = Δt·(jΔV·i²/2 − ir/2)
    B = dt * (V_j * i_arr**2 / 2.0 - i_arr * p.r / 2.0)

    # ---- H (difusión en S, lado derecho en i) ----
    # Origen: [VS²/2·(1/ΔS²) + rS/2·(1/ΔS)]·Δt = Δt·(ir/2 + jΔV·i²/2)
    H = dt * (i_arr * p.r / 2.0 + V_j * i_arr**2 / 2.0)

    # ---- D (difusión en V, lado inferior en j) ----
    # Origen: [δ²V/(2ΔV²) − μ_V/(2ΔV)]·Δt
    #       = Δt·[δ²·(jΔV)/(2ΔV²) − μ_V/(2ΔV)]
    #       = Δt·[δ²j/(2ΔV) − μ_V/(2ΔV)]
    D = dt * (p.delta**2 * j_arr / (2.0 * dV) - mu_V / (2.0 * dV))

    # ---- FC (difusión en V, lado superior en j) ----
    # Origen: [μ_V/(2ΔV) + δ²j/(2ΔV)]·Δt
    FC = dt * (mu_V / (2.0 * dV) + p.delta**2 * j_arr / (2.0 * dV))

    # ---- E (nodo central — controla estabilidad) ----
    # e_{i,j} = 1 − Δt·(jΔV·i² + δ²j/ΔV)
    # La condición e_{i,j} ≥ 0 es EXACTAMENTE la condición de estabilidad.
    # Si Δt es demasiado grande, e se vuelve negativo → el esquema diverge.
    E = 1.0 - dt * (V_j * i_arr**2 + p.delta**2 * j_arr / dV)

    return A, B, D, E, FC, H


def un_paso_atras(
    F_next: np.ndarray,
    coefs: Tuple[np.ndarray, ...],
    q: float,
    Ns: int, Nv: int
) -> np.ndarray:
    """
    Ejecuta UN paso temporal hacia atrás del esquema explícito.

    Dado F^{n+1}, calcula F^n usando las ecuaciones (19)–(24) del paper.

    La marcha temporal es REGRESIVA (de t=T hacia t=0):
      - Se conoce F^{Nt} = condición terminal max{S−K, 0}
      - Se aplica este operador Nt veces para obtener F^0 = precio actual

    Estructura del dominio:
      ┌───────────────────────────────────────────────┐
      │ j=Nv   Frontera 2: extrapolación V_Nv+1       │
      │                                               │
      │ 1≤j≤Nv-1  Nodos interiores: ec.(19)           │
      │                                               │
      │ j=0    Frontera 4: extrapolación V_{-1}       │
      └───────────────────────────────────────────────┘
        i=0          1≤i≤Ns-1           i=Ns
        F=0          interior           Frontera 3

    Args:
        F_next: F en el paso n+1, shape (Ns+1, Nv+1)
        coefs:  tupla (A, B, D, E, FC, H)
        q:      factor 1/(rΔt+1)
        Ns, Nv: dimensiones de la malla

    Returns:
        F: valores actualizados en el paso n, shape (Ns+1, Nv+1)
    """
    A, B, D, E, FC, H = coefs
    F = np.zeros((Ns + 1, Nv + 1))

    # ==========================================================================
    # FRONTERA 1: i=0, todos los j → F(t,0,V) = 0
    # ==========================================================================
    # Condición de frontera ec.(15) del paper: F(t,0,V)=0.
    # Justificación: si S=0, el activo nunca llegará a S>K, la opción vale 0.
    F[0, :] = 0.0  # ya inicializado en cero

    # ==========================================================================
    # NODOS INTERIORES: 1 ≤ i ≤ Ns−1,  1 ≤ j ≤ Nv−1
    # Ecuación (19) del paper — forma vectorizada con numpy.
    # Cada operación slice cubre los (Ns−1)·(Nv−1) nodos de una sola vez.
    # ==========================================================================
    # Coeficientes en la región interior (sub-arrays sin fronteras)
    a_ = A[1:Ns, 1:Nv]    # a = m  (cruce)
    b_ = B[1:Ns, 1:Nv]    # b
    d_ = D[1:Ns, 1:Nv]    # d
    e_ = E[1:Ns, 1:Nv]    # e  (central)
    f_ = FC[1:Ns, 1:Nv]   # f
    h_ = H[1:Ns, 1:Nv]    # h

    F[1:Ns, 1:Nv] = q * (
        # ── Columna i−1 (vecinos izquierdos en S) ──────────────────────────
        a_  * F_next[0:Ns-1, 0:Nv-1]   # a · F_{i-1, j-1}  (cruce positivo)
      + b_  * F_next[0:Ns-1, 1:Nv  ]   # b · F_{i-1, j}    (difusión S)
      - a_  * F_next[0:Ns-1, 2:Nv+1]   # c=−a · F_{i-1,j+1}(cruce negativo)
        # ── Columna i (nodo central y vecinos verticales en V) ───────────
      + d_  * F_next[1:Ns,   0:Nv-1]   # d · F_{i, j-1}    (difusión V−)
      + e_  * F_next[1:Ns,   1:Nv  ]   # e · F_{i, j}      (central)
      + f_  * F_next[1:Ns,   2:Nv+1]   # f · F_{i, j+1}    (difusión V+)
        # ── Columna i+1 (vecinos derechos en S) ────────────────────────────
      - a_  * F_next[2:Ns+1, 0:Nv-1]   # g=−a · F_{i+1,j-1}(cruce negativo)
      + h_  * F_next[2:Ns+1, 1:Nv  ]   # h · F_{i+1, j}    (difusión S+)
      + a_  * F_next[2:Ns+1, 2:Nv+1]   # m=a · F_{i+1,j+1} (cruce positivo)
    )

    # ==========================================================================
    # FRONTERA 4: j=0,  1 ≤ i ≤ Ns−1
    # Ecuación (24) del paper.
    # ==========================================================================
    # V=0 genera el nodo FICTICIO j=−1 al usar diferencias centradas en V.
    # Se elimina por extrapolación lineal: F_{i,−1} = 2·F_{i,0} − F_{i,1}
    # Al sustituir en ec.(19), los términos con a se cancelan (j=0 → a=0)
    # y se obtiene:
    #   F^n_{i,0} = q·[b·F_{i-1,0} + (2d+e)·F_{i,0} + (f−d)·F_{i,1} + h·F_{i+1,0}]
    b0 = B[1:Ns, 0];   d0 = D[1:Ns, 0];   e0 = E[1:Ns, 0]
    f0 = FC[1:Ns, 0];  h0 = H[1:Ns, 0]

    F[1:Ns, 0] = q * (
        b0           * F_next[0:Ns-1, 0]  # b · F_{i-1, 0}
      + (2*d0 + e0)  * F_next[1:Ns,   0]  # (2d+e) · F_{i, 0}  ← nodo ficticio absorbido
      + (f0 - d0)    * F_next[1:Ns,   1]  # (f−d) · F_{i, 1}
      + h0           * F_next[2:Ns+1, 0]  # h · F_{i+1, 0}
    )

    # ==========================================================================
    # FRONTERA 2: j=Nv,  1 ≤ i ≤ Ns−1
    # Ecuación (22) del paper.
    # ==========================================================================
    # V=Vmax genera nodo ficticio j=Nv+1.
    # Extrapolación: F_{i,Nv+1} = 2·F_{i,Nv} − F_{i,Nv−1}
    # Sustituyendo en ec.(19) y usando c=−a, g=−a, m=a:
    #   (a−c)=2a, (b+2c)=b−2a, (g−m)=−2a, (h+2m)=h+2a
    #
    # F^n_{i,Nv} = q·[2a·F_{i-1,Nv-1} + (b−2a)·F_{i-1,Nv}
    #               + (d−f)·F_{i,Nv-1} + (e+2f)·F_{i,Nv}
    #               + (−2a)·F_{i+1,Nv-1} + (h+2a)·F_{i+1,Nv}]
    aN = A[1:Ns, Nv];   bN = B[1:Ns, Nv];   dN = D[1:Ns, Nv]
    eN = E[1:Ns, Nv];   fN = FC[1:Ns, Nv];  hN = H[1:Ns, Nv]

    F[1:Ns, Nv] = q * (
        2*aN         * F_next[0:Ns-1, Nv-1]  # (a−c)=2a · F_{i-1, Nv-1}
      + (bN - 2*aN)  * F_next[0:Ns-1, Nv  ]  # (b+2c) · F_{i-1, Nv}
      + (dN - fN)    * F_next[1:Ns,   Nv-1]  # (d−f) · F_{i, Nv-1}
      + (eN + 2*fN)  * F_next[1:Ns,   Nv  ]  # (e+2f) · F_{i, Nv}
      + (-2*aN)      * F_next[2:Ns+1, Nv-1]  # (g−m)=−2a · F_{i+1, Nv-1}
      + (hN + 2*aN)  * F_next[2:Ns+1, Nv  ]  # (h+2m)=h+2a · F_{i+1, Nv}
    )

    # ==========================================================================
    # FRONTERA 3: i=Ns,  1 ≤ j ≤ Nv−1
    # Ecuación (23) del paper.
    # ==========================================================================
    # S=Smax genera nodo ficticio i=Ns+1.
    # Extrapolación: F_{Ns+1,j} = 2·F_{Ns,j} − F_{Ns-1,j}
    # Sustituyendo en ec.(19) y usando c=g=−a, m=a:
    #   (a−g)=2a, (b−h)=−dt·i·r, (c−m)=−2a
    #   (d+2g)=d−2a, (e+2h), (f+2m)=f+2a
    aS = A[Ns, 1:Nv];   bS = B[Ns, 1:Nv];   dS_c = D[Ns, 1:Nv]
    eS = E[Ns, 1:Nv];   fS = FC[Ns, 1:Nv];  hS = H[Ns, 1:Nv]

    F[Ns, 1:Nv] = q * (
        2*aS          * F_next[Ns-1, 0:Nv-1]  # (a−g)=2a · F_{Ns-1, j-1}
      + (bS - hS)     * F_next[Ns-1, 1:Nv  ]  # (b−h) · F_{Ns-1, j}
      + (-2*aS)       * F_next[Ns-1, 2:Nv+1]  # (c−m)=−2a · F_{Ns-1, j+1}
      + (dS_c - 2*aS) * F_next[Ns,   0:Nv-1]  # (d+2g)=d−2a · F_{Ns, j-1}
      + (eS + 2*hS)   * F_next[Ns,   1:Nv  ]  # (e+2h) · F_{Ns, j}
      + (fS + 2*aS)   * F_next[Ns,   2:Nv+1]  # (f+2m)=f+2a · F_{Ns, j+1}
    )

    # Esquinas de i=Ns: extrapolación lineal desde los nodos interiores vecinos
    # (impacto mínimo sobre el precio en (S0,V0) que está lejos de la frontera)
    F[Ns, 0]  = max(0.0, 2.0*F[Ns, 1]    - F[Ns, 2])
    F[Ns, Nv] = max(0.0, 2.0*F[Ns, Nv-1] - F[Ns, Nv-2])

    # Garantizar positividad global (Teorema 5.1.1 del paper)
    F = np.maximum(F, 0.0)
    return F


# ==============================================================================
# SECCIÓN 4: RESOLVER EL ESQUEMA COMPLETO
# ==============================================================================

def resolver_esquema_fd(
    Ns: int, Nv: int, p: ScottParams
) -> Tuple[float, int, float, np.ndarray]:
    """
    Resuelve la EDP completa del modelo de Scott con el esquema explícito de DF.

    Algoritmo de marcha temporal hacia atrás:
      1. Calcular Nt_min para garantizar estabilidad (Lema 5.1)
      2. Inicializar F^{Nt}_{i,j} = max{iΔS − K, 0}  (condición terminal)
      3. Para n = Nt−1, ..., 0:  F^n = un_paso_atras(F^{n+1})
      4. Interpolar bilinealmente para obtener F(0, S₀, V₀)

    Args:
        Ns, Nv: dimensiones de la malla
        p:      parámetros del modelo

    Returns:
        (precio, Nt, dt, superficie_F)
        precio:       F_Δ(0, S₀, V₀) — precio de la opción call europea
        Nt:           número de pasos temporales usados
        dt:           paso temporal Δt = T/Nt
        superficie_F: array (Ns+1, Nv+1) con F(0,·,·)
    """
    # ---- Pasos de la malla ----
    dS = p.S_max / Ns    # ΔS = Smax/Ns
    dV = p.V_max / Nv    # ΔV = Vmax/Nv

    # ---- Número mínimo de pasos temporales (garantía de estabilidad) ----
    Nt = calcular_Nt_min(Ns, Nv, p)
    dt = p.T / Nt        # Δt = T/Nt

    # Factor de descuento del esquema: q = 1/(rΔt+1)
    # Viene de despejar F^n de la ecuación rF ≈ (F^{n+1}−F^n)/Δt + ...
    q = 1.0 / (p.r * dt + 1.0)

    # ---- Precomputar coeficientes (son constantes — no dependen de n) ----
    # Esto ahorra recalcularlos en cada uno de los Nt pasos temporales
    coefs = construir_coeficientes(Ns, Nv, dS, dV, dt, p)

    # ---- Condición terminal: F(T, S_i, V_j) = max{S_i − K, 0} ----
    # La condición terminal no depende de V (el payoff de la call).
    # F[i, j] ≈ F(t, i·ΔS, j·ΔV)
    indices_S = np.arange(Ns + 1, dtype=float)
    S_grid = indices_S * dS   # S_i = i·ΔS
    F = np.maximum(S_grid[:, np.newaxis] - p.K, 0.0) * np.ones((1, Nv + 1))

    # ---- Marcha temporal hacia atrás: Nt pasos ----
    # Partimos de F^{Nt} (condición terminal) y aplicamos el operador Nt veces.
    # Al terminar, F contiene la aproximación de F^0 = precio en t=0.
    for _ in range(Nt):
        F = un_paso_atras(F, coefs, q, Ns, Nv)

    # ---- Interpolación bilineal para obtener F(0, S₀, V₀) ----
    # S₀ y V₀ no caen necesariamente en un nodo exacto de la malla.
    # Calculamos los pesos de la interpolación bilineal entre los 4 nodos vecinos.
    i_exacto = p.S0 / dS           # posición real en S: puede no ser entero
    j_exacto = p.V0 / dV           # posición real en V: puede no ser entero

    i_bajo  = int(min(i_exacto, Ns - 1))
    i_alto  = min(i_bajo + 1, Ns)
    j_bajo  = int(min(j_exacto, Nv - 1))
    j_alto  = min(j_bajo + 1, Nv)

    # Pesos para la interpolación bilineal:
    # precio ≈ (1−αi)(1−αj)·F[i_bajo,j_bajo] + αi(1−αj)·F[i_alto,j_bajo] + ...
    ai = i_exacto - i_bajo   # peso del nodo derecho en S
    aj = j_exacto - j_bajo   # peso del nodo superior en V

    precio = (
        (1-ai) * (1-aj) * F[i_bajo,  j_bajo ]
      +    ai  * (1-aj) * F[i_alto,  j_bajo ]
      + (1-ai) *    aj  * F[i_bajo,  j_alto ]
      +    ai  *    aj  * F[i_alto,  j_alto ]
    )

    return precio, Nt, dt, F


# ==============================================================================
# SECCIÓN 5: SOLUCIÓN DE REFERENCIA
# ==============================================================================

def calcular_solucion_referencia(
    p: ScottParams,
    Ns_ref: int = 200,
    Nv_ref: int = 123
) -> float:
    """
    Calcula F_ref con la malla fina del paper (Tabla 1).

    Esta solución actúa como 'verdad' frente a la cual medir el error
    de las mallas candidatas. El error de F_ref sí mismo frente a Monte Carlo
    es ~0.001–0.006 (ver Tabla 2 del paper).

    Args:
        p:           parámetros del modelo
        Ns_ref, Nv_ref: dimensiones de la malla de referencia

    Returns:
        F_ref: precio de referencia F_Δ(0, S₀, V₀) con malla fina
    """
    print(f"\nCalculando solución de referencia (Ns={Ns_ref}, Nv={Nv_ref})...")
    t0 = time.time()

    F_ref, Nt_ref, dt_ref, _ = resolver_esquema_fd(Ns_ref, Nv_ref, p)
    costo_ref = Ns_ref * Nv_ref * Nt_ref
    elapsed = time.time() - t0

    print(f"  F_ref = {F_ref:.6f}")
    print(f"  Nt = {Nt_ref}  |  Δt = {dt_ref:.3e}  |  ΔS = {p.S_max/Ns_ref:.4f}"
          f"  |  ΔV = {p.V_max/Nv_ref:.6f}")
    print(f"  Costo Nt·Ns·Nv = {costo_ref:,}  |  Tiempo: {elapsed:.2f}s")

    return F_ref


# ==============================================================================
# SECCIÓN 6: EVALUACIÓN DE UNA MALLA CANDIDATA
# ==============================================================================

def evaluar_malla(
    Ns: int, Nv: int,
    p: ScottParams,
    F_ref: float
) -> Dict:
    """
    Evalúa una malla candidata (Ns, Nv) y retorna todas sus métricas.

    Para cada malla candidata:
      1. Verificar las condiciones adicionales del Lema 5.1
      2. Calcular Nt_min y el costo N_t·N_s·N_v
      3. Resolver el esquema explícito para obtener F_Δ(0,S₀,V₀)
      4. Calcular el error absoluto |F_Δ − F_ref|
      5. Medir el tiempo de ejecución

    Args:
        Ns, Nv:  dimensiones de la malla
        p:       parámetros del modelo
        F_ref:   precio de referencia

    Returns:
        Diccionario con claves: factible, Ns, Nv, Nt, precio, error, costo, tiempo, dt, dS, dV
        Si no es factible: {'factible': False, 'razon': ..., 'Ns': ..., 'Nv': ...}
    """
    # Verificar condiciones adicionales del Lema 5.1
    es_estable, msg = verificar_lema51(Ns, Nv, p)
    if not es_estable:
        return {'factible': False, 'razon': msg, 'Ns': Ns, 'Nv': Nv}

    # Resolver el esquema y medir tiempo
    t0 = time.time()
    try:
        precio, Nt, dt, F_superficie = resolver_esquema_fd(Ns, Nv, p)
    except Exception as exc:
        return {'factible': False, 'razon': str(exc), 'Ns': Ns, 'Nv': Nv}
    elapsed = time.time() - t0

    return {
        'factible':    True,
        'Ns':          Ns,
        'Nv':          Nv,
        'Nt':          Nt,
        'precio':      precio,
        'error':       abs(precio - F_ref),
        'costo':       Ns * Nv * Nt,
        'tiempo':      elapsed,
        'dt':          dt,
        'dS':          p.S_max / Ns,
        'dV':          p.V_max / Nv,
        'F_superficie': F_superficie
    }


# ==============================================================================
# SECCIÓN 7: BÚSQUEDA BINARIA POR COORDENADA
# ==============================================================================
#
# FUNDAMENTO MATEMÁTICO:
# La búsqueda binaria es válida porque el error es (aproximadamente)
# MONÓTONAMENTE DECRECIENTE en Ns y Nv:
#
#   error(Ns, Nv) ≈ C₁·ΔS² + C₂·ΔV² + C₃·Δt    (análisis de consistencia)
#                 = C₁·(Smax/Ns)² + C₂·(Vmax/Nv)² + C₃·(T/Nt)
#
# Como Ns↑ → ΔS↓ → error↓, existe un umbral Ns* tal que:
#   error(Ns, Nv) > ε  para Ns < Ns*
#   error(Ns, Nv) ≤ ε  para Ns ≥ Ns*
#
# La bisección encuentra Ns* en O(log(Ns_hi)) evaluaciones del esquema FD.
#
# COMPLEJIDAD TOTAL DEL DESCENSO COORDINADO:
#   O(max_iter × (log(Ns_max) + log(Nv_max)) × T_FD(Ns_opt, Nv_opt))
# donde T_FD es el costo de una evaluación del esquema FD.

def busqueda_binaria_Ns(
    Nv_fijo: int,
    p: ScottParams,
    F_ref: float,
    epsilon: float,
    Ns_lo: int,
    Ns_hi: int,
    verbose: bool = False
) -> Tuple[int, Dict]:
    """
    Búsqueda binaria para el mínimo Ns con error ≤ ε (Nv fijo).

    Invariante del bucle:
      error(Ns_hi, Nv_fijo) ≤ ε  (Ns_hi es siempre factible)
      error(Ns_lo−1, ...) > ε    (todo lo menor que Ns_lo es infactible)

    Args:
        Nv_fijo:       Nv fijo en esta iteración del descenso
        p, F_ref, epsilon: parámetros del problema
        Ns_lo, Ns_hi:  intervalo de búsqueda inicial
        verbose:       imprimir cada evaluación

    Returns:
        (Ns_opt, resultado): Ns mínimo factible y su dict de métricas
    """
    # Verificar que Ns_hi satisface la precisión requerida
    res_hi = evaluar_malla(Ns_hi, Nv_fijo, p, F_ref)
    if not res_hi['factible'] or res_hi['error'] > epsilon:
        if verbose:
            print(f"    ⚠ Ns={Ns_hi} no alcanza ε={epsilon}; se mantiene como máximo")
        return Ns_hi, res_hi

    # Si ya el extremo inferior es suficiente, retornar directamente
    res_lo = evaluar_malla(Ns_lo, Nv_fijo, p, F_ref)
    if res_lo['factible'] and res_lo['error'] <= epsilon:
        return Ns_lo, res_lo

    # Búsqueda binaria estándar sobre el entero mínimo factible
    mejor_Ns = Ns_hi
    mejor_res = res_hi

    while Ns_lo < Ns_hi:
        Ns_mid = (Ns_lo + Ns_hi) // 2
        res_mid = evaluar_malla(Ns_mid, Nv_fijo, p, F_ref)

        if verbose:
            estado = "✓" if (res_mid['factible'] and res_mid['error'] <= epsilon) else "✗"
            err_str = f"{res_mid['error']:.4f}" if res_mid['factible'] else "infactible"
            print(f"      [{estado}] Ns={Ns_mid}: error={err_str}")

        if res_mid['factible'] and res_mid['error'] <= epsilon:
            # Ns_mid es factible → buscar más pequeño (ir a la izquierda)
            mejor_Ns = Ns_mid
            mejor_res = res_mid
            Ns_hi = Ns_mid
        else:
            # Ns_mid no es factible → necesitamos Ns más grande (ir a la derecha)
            Ns_lo = Ns_mid + 1

    return mejor_Ns, mejor_res


def busqueda_binaria_Nv(
    Ns_fijo: int,
    p: ScottParams,
    F_ref: float,
    epsilon: float,
    Nv_lo: int,
    Nv_hi: int,
    verbose: bool = False
) -> Tuple[int, Dict]:
    """
    Búsqueda binaria para el mínimo Nv con error ≤ ε (Ns fijo).

    Restricción adicional del Lema 5.1: Nv ≤ Ns.
    Por tanto el intervalo de búsqueda se acota por min(Nv_hi, Ns_fijo).

    Args:
        Ns_fijo:       Ns fijo en esta iteración del descenso
        p, F_ref, epsilon: parámetros del problema
        Nv_lo, Nv_hi:  intervalo de búsqueda inicial
        verbose:       imprimir cada evaluación

    Returns:
        (Nv_opt, resultado): Nv mínimo factible y su dict de métricas
    """
    # El Lema 5.1 exige Ns ≥ Nv → no tiene sentido buscar Nv > Ns
    Nv_hi = min(Nv_hi, Ns_fijo)
    Nv_lo = min(Nv_lo, Nv_hi)

    # Verificar extremo superior
    res_hi = evaluar_malla(Ns_fijo, Nv_hi, p, F_ref)
    if not res_hi['factible'] or res_hi['error'] > epsilon:
        if verbose:
            print(f"    ⚠ Nv={Nv_hi} no alcanza ε={epsilon}")
        return Nv_hi, res_hi

    # Verificar si el extremo inferior ya es suficiente
    res_lo = evaluar_malla(Ns_fijo, Nv_lo, p, F_ref)
    if res_lo['factible'] and res_lo['error'] <= epsilon:
        return Nv_lo, res_lo

    # Búsqueda binaria
    mejor_Nv = Nv_hi
    mejor_res = res_hi

    while Nv_lo < Nv_hi:
        Nv_mid = (Nv_lo + Nv_hi) // 2
        res_mid = evaluar_malla(Ns_fijo, Nv_mid, p, F_ref)

        if verbose:
            estado = "✓" if (res_mid['factible'] and res_mid['error'] <= epsilon) else "✗"
            err_str = f"{res_mid['error']:.4f}" if res_mid['factible'] else "infactible"
            print(f"      [{estado}] Nv={Nv_mid}: error={err_str}")

        if res_mid['factible'] and res_mid['error'] <= epsilon:
            mejor_Nv = Nv_mid
            mejor_res = res_mid
            Nv_hi = Nv_mid
        else:
            Nv_lo = Nv_mid + 1

    return mejor_Nv, mejor_res


# ==============================================================================
# SECCIÓN 8: DESCENSO COORDINADO PRINCIPAL
# ==============================================================================
#
# ALGORITMO COMPLETO:
#
#   Inicializar (Ns^0, Nv^0) con la malla del paper
#   Para k = 1, 2, ..., max_iter:
#     ── Paso A: minimizar sobre Ns con Nv^{k-1} fijo ──
#     Ns^k = min{Ns ∈ ℕ : Ns≥Nv^{k-1}, error(Ns, Nv^{k-1})≤ε}  ← bisección
#
#     ── Paso B: minimizar sobre Nv con Ns^k fijo ──
#     Nv^k = min{Nv ∈ ℕ : Nv≤Ns^k, error(Ns^k, Nv)≤ε}           ← bisección
#
#     Si (Ns^k, Nv^k) = (Ns^{k-1}, Nv^{k-1}): CONVERGIDO → detener
#
# CONVERGENCIA:
#   El costo J^k = Nt_min(Ns^k, Nv^k)·Ns^k·Nv^k es una sucesión de enteros
#   no negativos, estrictamente decreciente hasta la convergencia.
#   Como está acotada inferiormente por 1, la sucesión converge en finitos pasos.

def descenso_coordinado(
    p: ScottParams,
    F_ref: float,
    epsilon: float  = 0.05,
    Ns_init: int    = 200,
    Nv_init: int    = 123,
    max_iter: int   = 20,
    verbose: bool   = True
) -> Dict:
    """
    Algoritmo de Descenso Coordinado para minimizar Nt·Ns·Nv.

    En cada iteración se minimizan alternativamente las dos coordenadas
    (Ns y Nv) usando búsqueda binaria. El proceso converge cuando ninguna
    de las dos coordenadas puede reducirse más sin violar la cota de error.

    Args:
        p:        parámetros del modelo de Scott
        F_ref:    precio de referencia (malla fina)
        epsilon:  tolerancia máxima de error absoluto |F_Δ − F_ref| ≤ ε
        Ns_init:  inicialización de Ns (conveniente: malla del paper)
        Nv_init:  inicialización de Nv
        max_iter: máximo de iteraciones del descenso coordinado
        verbose:  imprimir progreso detallado

    Returns:
        dict con: Ns_opt, Nv_opt, resultado, historial, F_ref, epsilon
    """
    if verbose:
        print("\n" + "=" * 70)
        print("DESCENSO COORDINADO — INICIO DE OPTIMIZACIÓN")
        print("=" * 70)
        print(f"  Tolerancia:          ε = {epsilon}")
        print(f"  Inicialización:      (Ns, Nv) = ({Ns_init}, {Nv_init})")
        print(f"  Precio referencia:   F_ref = {F_ref:.6f}")
        print(f"  Precio Monte Carlo:  (para K=80, T=0.25) ≈ 20.992683 [Tabla 2 paper]")
        print("-" * 70)

    Ns_curr = Ns_init
    Nv_curr = Nv_init
    historial = []  # registro de cada iteración para análisis posterior

    # ---- Evaluar el punto inicial ----
    res_init = evaluar_malla(Ns_curr, Nv_curr, p, F_ref)
    if res_init['factible']:
        historial.append({
            'iter': 0, 'fase': 'inicio',
            'Ns': Ns_curr, 'Nv': Nv_curr,
            'Nt': res_init['Nt'], 'costo': res_init['costo'],
            'precio': res_init['precio'], 'error': res_init['error']
        })
        if verbose:
            print(f"\n  Punto inicial: Ns={Ns_curr}, Nv={Nv_curr}, "
                  f"Nt={res_init['Nt']}, costo={res_init['costo']:,}, "
                  f"error={res_init['error']:.6f}")

    # ---- Bucle principal del descenso coordinado ----
    for k in range(1, max_iter + 1):
        if verbose:
            print(f"\n{'─'*70}")
            print(f"  ITERACIÓN k={k}")

        # ================================================================
        # PASO A: Minimizar sobre Ns con Nv^{k-1} fijo
        # ================================================================
        # Buscamos el Ns más pequeño ≥ Nv (Lema 5.1) con error ≤ ε.
        # El intervalo de búsqueda es [max(Nv_curr, 10), Ns_curr].
        # Solo tiene sentido buscar Ns ≤ Ns_curr (no queremos aumentar).
        if verbose:
            print(f"\n  [Paso A] Optimizando Ns con Nv={Nv_curr} fijo...")

        Ns_nuevo, res_A = busqueda_binaria_Ns(
            Nv_fijo  = Nv_curr,
            p        = p,
            F_ref    = F_ref,
            epsilon  = epsilon,
            Ns_lo    = max(Nv_curr, 10),   # Lema 5.1: Ns ≥ Nv
            Ns_hi    = Ns_curr,             # no buscar más allá del actual
            verbose  = verbose
        )

        if verbose and res_A.get('factible'):
            print(f"    → Ns* = {Ns_nuevo}  "
                  f"(reducción: {Ns_curr}→{Ns_nuevo}={Ns_curr-Ns_nuevo})")
            print(f"       error = {res_A['error']:.6f}  |  costo = {res_A['costo']:,}")

        # ================================================================
        # PASO B: Minimizar sobre Nv con Ns^k fijo
        # ================================================================
        # Buscamos el Nv más pequeño ≥ 10 con error ≤ ε, restringido a Nv≤Ns_nuevo.
        if verbose:
            print(f"\n  [Paso B] Optimizando Nv con Ns={Ns_nuevo} fijo...")

        Nv_nuevo, res_B = busqueda_binaria_Nv(
            Ns_fijo  = Ns_nuevo,
            p        = p,
            F_ref    = F_ref,
            epsilon  = epsilon,
            Nv_lo    = 10,
            Nv_hi    = Nv_curr,             # no buscar más allá del actual
            verbose  = verbose
        )

        if verbose and res_B.get('factible'):
            print(f"    → Nv* = {Nv_nuevo}  "
                  f"(reducción: {Nv_curr}→{Nv_nuevo}={Nv_curr-Nv_nuevo})")
            print(f"       error = {res_B['error']:.6f}  |  costo = {res_B['costo']:,}")

        # ---- Registrar iteración ----
        res_iter = res_B if res_B.get('factible') else evaluar_malla(Ns_nuevo, Nv_nuevo, p, F_ref)
        if res_iter.get('factible'):
            historial.append({
                'iter': k, 'fase': 'descenso',
                'Ns': Ns_nuevo, 'Nv': Nv_nuevo,
                'Nt': res_iter['Nt'], 'costo': res_iter['costo'],
                'precio': res_iter['precio'], 'error': res_iter['error']
            })

        # ================================================================
        # CRITERIO DE CONVERGENCIA: ¿cambió alguna variable?
        # ================================================================
        if Ns_nuevo == Ns_curr and Nv_nuevo == Nv_curr:
            if verbose:
                print(f"\n  ✓ CONVERGENCIA en iteración k={k}")
                print(f"    (Ns, Nv) = ({Ns_nuevo}, {Nv_nuevo}) — sin cambios")
            break

        # Actualizar para la siguiente iteración
        Ns_curr = Ns_nuevo
        Nv_curr = Nv_nuevo

    # ---- Resultado final ----
    resultado_final = evaluar_malla(Ns_curr, Nv_curr, p, F_ref)

    if verbose:
        print("\n" + "=" * 70)
        print("SOLUCIÓN ÓPTIMA")
        print("=" * 70)
        if resultado_final['factible']:
            Nt_paper    = calcular_Nt_min(200, 123, p)
            costo_paper = 200 * 123 * Nt_paper
            reduccion   = (1 - resultado_final['costo'] / costo_paper) * 100

            print(f"  Ns = {Ns_curr}")
            print(f"  Nv = {Nv_curr}")
            print(f"  Nt = {resultado_final['Nt']}")
            print(f"  ΔS = {resultado_final['dS']:.4f}  |  "
                  f"ΔV = {resultado_final['dV']:.6f}  |  "
                  f"Δt = {resultado_final['dt']:.3e}")
            print(f"  Precio F_Δ  = {resultado_final['precio']:.6f}")
            print(f"  Error       = {resultado_final['error']:.6f}  "
                  f"(tolerancia ε = {epsilon})")
            print(f"  Costo óptimo= {resultado_final['costo']:,}")
            print(f"  Tiempo      = {resultado_final['tiempo']:.3f}s")
            print(f"\n  Comparación con la malla del paper (Ns=200, Nv=123):")
            print(f"    Costo paper = {costo_paper:,}")
            print(f"    Reducción   = {reduccion:.1f}%")
        print("=" * 70)

    return {
        'Ns_opt':     Ns_curr,
        'Nv_opt':     Nv_curr,
        'resultado':  resultado_final,
        'historial':  historial,
        'F_ref':      F_ref,
        'epsilon':    epsilon
    }


# ==============================================================================
# SECCIÓN 10: VISUALIZACIÓN
# ==============================================================================

def visualizar_resultados(
    opt_result: Dict,
    p: ScottParams
):
    """
    Genera 3 gráficas de los resultados:
      1. Convergencia del descenso coordinado (costo y error vs. iteración)
      2. Trayectoria en el espacio (Ns, Nv)
      3. Superficie de precios F(0,S,V) con la malla óptima
    """
    historial    = opt_result['historial']
    res_opt      = opt_result['resultado']
    Ns_opt       = opt_result['Ns_opt']
    Nv_opt       = opt_result['Nv_opt']
    epsilon_tol  = opt_result['epsilon']

    n_plots = 3
    fig = plt.figure(figsize=(6 * n_plots, 5))
    fig.suptitle("Optimización Descenso Coordinado — Modelo de Scott (1987)",
                 fontsize=13, y=1.01)

    # ---- Gráfica 1: Convergencia ----
    ax1 = fig.add_subplot(1, n_plots, 1)
    iters  = [h['iter']  for h in historial]
    costos = [h['costo'] for h in historial]
    errores= [h['error'] for h in historial]

    ax1b = ax1.twinx()
    l1, = ax1.plot(iters, [c/1e6 for c in costos], 'b-o', lw=2, ms=8, label='Costo (M nodos)')
    l2, = ax1b.plot(iters, errores, 'r--s', lw=2, ms=8, label='Error |F_Δ−F_ref|')
    ax1b.axhline(epsilon_tol, color='salmon', ls=':', alpha=0.8, label=f'ε={epsilon_tol}')
    ax1.set_xlabel('Iteración k');  ax1.set_ylabel('Costo (millones de nodos)', color='b')
    ax1b.set_ylabel('Error absoluto', color='r')
    ax1.set_title('Convergencia del descenso')
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc='upper right', fontsize=9)
    ax1.grid(alpha=0.3)

    # ---- Gráfica 2: Trayectoria en (Ns, Nv) ----
    ax2 = fig.add_subplot(1, n_plots, 2)
    Ns_h = [h['Ns'] for h in historial]
    Nv_h = [h['Nv'] for h in historial]
    sc = ax2.scatter(Ns_h, Nv_h, c=iters, cmap='viridis', s=120, zorder=5)
    ax2.plot(Ns_h, Nv_h, 'k--', alpha=0.4, lw=1)
    for h in historial:
        ax2.annotate(f"k={h['iter']}", (h['Ns'], h['Nv']),
                     textcoords="offset points", xytext=(5, 5), fontsize=8)
    # Línea Ns=Nv (frontera del Lema 5.1)
    rng = np.linspace(min(Ns_h)-5, max(Ns_h)+5, 50)
    ax2.plot(rng, rng, 'r:', alpha=0.4, label='Ns = Nv (Lema 5.1)')
    plt.colorbar(sc, ax=ax2, label='Iteración')
    ax2.set_xlabel('$N_s$');  ax2.set_ylabel('$N_v$')
    ax2.set_title('Trayectoria del descenso')
    ax2.legend(fontsize=8);  ax2.grid(alpha=0.3)

    # ---- Gráfica 3: Superficie de precios (malla óptima) ----
    ax3 = fig.add_subplot(1, n_plots, 3, projection='3d')
    if res_opt.get('factible') and res_opt.get('F_superficie') is not None:
        dS_opt = p.S_max / Ns_opt
        dV_opt = p.V_max / Nv_opt
        step_S = max(1, Ns_opt // 40)
        step_V = max(1, Nv_opt // 30)
        S_arr  = np.arange(0, Ns_opt + 1, step_S) * dS_opt
        V_arr  = np.arange(0, Nv_opt + 1, step_V) * dV_opt
        S_m, V_m = np.meshgrid(S_arr, V_arr, indexing='ij')
        F_plot   = res_opt['F_superficie'][::step_S, ::step_V]
        ax3.plot_surface(S_m, V_m, F_plot, cmap='viridis', alpha=0.85)
        ax3.set_xlabel('S');  ax3.set_ylabel('V');  ax3.set_zlabel('F(0,S,V)')
        ax3.set_title(f'Superficie de precios\n(Ns={Ns_opt}, Nv={Nv_opt})')

    plt.tight_layout()
    nombre_archivo = "resultados_optimizacion_scott.png"
    plt.savefig(nombre_archivo, dpi=150, bbox_inches='tight')
    print(f"\nGráficas guardadas en '{nombre_archivo}'")
    plt.close()


# ==============================================================================
# SECCIÓN 11: PROGRAMA PRINCIPAL
# ==============================================================================

def main():
    """
    Ejecuta el flujo completo de optimización del esquema FD del modelo de Scott.
    """
    print("=" * 70)
    print("OPTIMIZACIÓN NO LINEAL DISCRETA — MODELO DE SCOTT (1987)")
    print("Método: Descenso Coordinado con Búsqueda Binaria")
    print("=" * 70)

    # ------------------------------------------------------------------
    # PASO 1: Configurar parámetros (Tabla 1 del paper, T=0.25, K=80)
    # ------------------------------------------------------------------
    p = ScottParams(K=80.0, T=0.25)
    p.mostrar()

    # ------------------------------------------------------------------
    # PASO 2: Calcular la solución de referencia con la malla fina
    # ------------------------------------------------------------------
    # Esta malla reproduce el experimento T=1/4, K=80 de la Tabla 2 del paper.
    # Resultado esperado del paper: FD= 20.993983, MC_media≈20.992683
    F_ref = calcular_solucion_referencia(p, Ns_ref=200, Nv_ref=123)
    print(f"\n  Verificación vs. paper (Tabla 2, T=1/4, K=80):")
    print(f"  F_ref = {F_ref:.6f}  |  paper FD = 20.993983  "
          f"|  diferencia = {abs(F_ref-20.993983):.6f}")

    # ------------------------------------------------------------------
    # PASO 3: Ejecutar el Descenso Coordinado
    # ------------------------------------------------------------------
    # Tolerancia: ε=0.05 ≈ 0.2% del precio (~error menor que Monte Carlo)
    epsilon = 0.05

    opt = descenso_coordinado(
        p        = p,
        F_ref    = F_ref,
        epsilon  = epsilon,
        Ns_init  = 200,    # empezar desde la malla del paper
        Nv_init  = 123,
        max_iter = 15,
        verbose  = True
    )

    # ------------------------------------------------------------------
    # PASO 4: Visualizar resultados
    # ------------------------------------------------------------------
    visualizar_resultados(opt, p)

    # ------------------------------------------------------------------
    # PASO 5: Imprimir tabla resumen del historial
    # ------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("HISTORIAL DEL DESCENSO COORDINADO")
    print("=" * 75)
    print(f"{'k':>4} {'Ns':>6} {'Nv':>6} {'Nt':>8} {'Costo (M)':>12} "
          f"{'Precio':>12} {'Error':>10} {'≤ε?':>5}")
    print("-" * 75)
    for h in opt['historial']:
        ok = "✓" if h['error'] <= epsilon else "✗"
        print(f"{h['iter']:>4} {h['Ns']:>6} {h['Nv']:>6} {h['Nt']:>8} "
              f"{h['costo']/1e6:>12.2f} {h['precio']:>12.6f} "
              f"{h['error']:>10.6f} {ok:>5}")
    print("=" * 75)

    # Calcular reducción relativa
    Nt_paper    = calcular_Nt_min(200, 123, p)
    costo_paper = 200 * 123 * Nt_paper
    costo_opt   = opt['resultado']['costo']
    print(f"\nReducción de costo: {costo_paper:,} → {costo_opt:,} "
          f"= {(1 - costo_opt/costo_paper)*100:.1f}%")

    return opt


# ==============================================================================
# PUNTO DE ENTRADA
# ==============================================================================
if __name__ == "__main__":
    resultado = main()
