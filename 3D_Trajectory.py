import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

# --------------------
# 基础设置
# --------------------
np.random.seed(7)

n_qubits = 6
dev = qml.device("default.qubit", wires=n_qubits)
N = 20
t_vals = np.linspace(0, 1, N)
depth = 3
theta = np.random.uniform(0, np.pi, size=(depth, n_qubits, 3))
d = 6
lamba = 0.001

# --------------------
# PQC 定义
# --------------------
def PQC(t, theta):
    for layer in range(depth):
        for i in range(n_qubits):
            qml.RZ(theta[layer, i, 0] * t, wires=i)
            qml.RX(theta[layer, i, 1] * t, wires=i)
            qml.RZ(theta[layer, i, 2] * t, wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

@qml.qnode(dev)
def quantum_kernel(t1, t2, theta):
    PQC(t1, theta)
    qml.adjoint(PQC)(t2, theta)
    return qml.probs(wires=0)

def K(t1, t2, theta):
    return quantum_kernel(t1, t2, theta)[0]

def k_vec(t, t_vals, theta):
    return np.array([K(t, tj, theta) for tj in t_vals])

def dk_dt(t, t_vals, theta, eps=1e-3):
    return (k_vec(t + eps, t_vals, theta) - k_vec(t - eps, t_vals, theta)) / (2 * eps)

# --------------------
# 系统矩阵与外部激励
# --------------------
def generate_A(d, scale=2.0):
    A = -np.eye(d) * scale
    for i in range(d - 1):
        A[i, i + 1] = 1
        A[i + 1, i] = -1
    return A

def f_vec(t):
    return np.array([np.sin(2 * np.pi * t) for _ in range(d)])

x0 = np.linspace(1.0, 0.0, d)
I_d = np.eye(d)

def kron_vT(v): return np.kron(I_d, v.reshape(1, -1))  # (d, dN)
def kron_v(v):  return np.kron(I_d, v.reshape(-1, 1))  # (dN, d)

def get_D_matrix(theta, A):
    D_mat = np.zeros((d * N, d * N))
    for t in t_vals:
        k_t = k_vec(t, t_vals, theta)
        dk_t = dk_dt(t, t_vals, theta)
        D_t = kron_vT(dk_t) - A @ kron_vT(k_t)   # (d, dN)
        D_mat += D_t.T @ D_t
    k0 = k_vec(0.0, t_vals, theta)
    D_mat += np.kron(I_d, np.outer(k0, k0))
    return D_mat

def get_R_vector(theta, A):
    R = np.zeros((d * N,))
    for t in t_vals:
        k_t = k_vec(t, t_vals, theta)
        dk_t = dk_dt(t, t_vals, theta)
        f_t = f_vec(t)
        D_t = kron_vT(dk_t) - A @ kron_vT(k_t)
        R += (D_t.T @ f_t).flatten()
    R += (kron_v(k_vec(0.0, t_vals, theta)) @ x0).flatten()
    return R

def get_K_block(theta):
    K_core = np.array([[K(ti, tj, theta) for tj in t_vals] for ti in t_vals])
    return np.kron(I_d, K_core)

def x_hat(t, t_vals, alpha, theta):
    k_t = k_vec(t, t_vals, theta)
    return (kron_vT(k_t) @ alpha).reshape(-1)

# --------------------
# 物理标签
# --------------------
def get_state_labels_physics(d):
    labels = [
        (r"$\varphi$", r"$\dot{\varphi}$"),
        (r"$\theta$",  r"$\dot{\theta}$"),
        (r"$\psi$",    r"$\dot{\psi}$")
    ]
    state_names = []
    for i in range(d):
        block = i // 2
        var = labels[block][i % 2] if block < len(labels) else rf"$x_{i}$"
        state_names.append(var)
    return state_names

# --------------------
# 实验数据
# --------------------
param_list = [0.5, 0.8, 1.2, 1.6, 2.0, 2.8, 3.6]
results = []

for scale in param_list:
    A = generate_A(d, scale=scale)
    def rhs(t, x): return A @ x + f_vec(t)
    sol = solve_ivp(rhs, t_span=(0, 1), y0=x0, t_eval=t_vals)
    true_sol = sol.y.T
    D = get_D_matrix(theta, A)
    R = get_R_vector(theta, A)
    K_blk = get_K_block(theta)
    alpha = np.linalg.solve(D + lamba * K_blk, R)
    approx_sol = np.array([x_hat(t, t_vals, alpha, theta) for t in t_vals])
    results.append((scale, true_sol, approx_sol))

# --------------------
# colormap 工具
# --------------------
def truncated_cmap(cmap, vmin=0.2, vmax=0.95, n=256):
    xs = np.linspace(vmin, vmax, n)
    new_colors = cmap(xs)
    return LinearSegmentedColormap.from_list(f"trunc_{cmap.name}", new_colors)

# --------------------
# 绘图函数
# --------------------
def plot_multi_param_3D_time_colored_analogous(t_vals, results, d, param_list):
    labels = get_state_labels_physics(d)
    num_pairs = d // 2
    base_names = ["Blues", "Greens", "Oranges", "Purples", "Reds", "PuBu", "YlGnBu"]
    while len(base_names) < len(results):
        base_names += base_names

    plt.rcParams.update({'font.size': 13})
    fig = plt.figure(figsize=(6.5 * num_pairs, 6.2))
    norm = Normalize(vmin=float(t_vals.min()), vmax=float(t_vals.max()))
    delta_t = (t_vals.max() - t_vals.min()) * 0.02
    global_legend_handles = []

    for p in range(num_pairs):
        ax = fig.add_subplot(1, num_pairs, p + 1, projection="3d")
        x_angle, x_rate = 2 * p, 2 * p + 1

        for (scale, true_sol, approx_sol), base in zip(results, base_names):
            base_cmap = cm.get_cmap(base)
            cmap_rk  = truncated_cmap(base_cmap, 0.25, 0.80)
            cmap_pqc = truncated_cmap(base_cmap, 0.55, 0.98)
            rk_colors  = cmap_rk(norm(t_vals))
            pqc_colors = cmap_pqc(norm(t_vals))

            ax.scatter(
                t_vals, true_sol[:, x_angle], true_sol[:, x_rate],
                c=rk_colors, marker='o', s=32, alpha=0.9, depthshade=False
            )
            ax.scatter(
                t_vals + delta_t, approx_sol[:, x_angle], approx_sol[:, x_rate],
                c=pqc_colors, marker='^', s=36, alpha=0.9, depthshade=False
            )

            if p == 0:
                mid_c_rk  = cmap_rk(norm(0.5))
                mid_c_pqc = cmap_pqc(norm(0.5))
                global_legend_handles.append(Line2D(
                    [0], [0], marker='o', linestyle='None', markersize=8,
                    markerfacecolor=mid_c_rk, markeredgecolor='none',
                    label=f"RK45 (scale={scale})"
                ))
                global_legend_handles.append(Line2D(
                    [0], [0], marker='^', linestyle='None', markersize=9,
                    markerfacecolor=mid_c_pqc, markeredgecolor='none',
                    label=f"PQC (scale={scale})"
                ))

        ax.set_xlabel("t")
        ax.set_ylabel(labels[x_angle])
        ax.set_zlabel(labels[x_rate])
        ax.set_title(f"({labels[x_angle]}, {labels[x_rate]})")

    # 图例放在下方，避免超出边界
    fig.legend(
        handles=global_legend_handles, fontsize=10,
        loc='lower center', bbox_to_anchor=(0.5, -0.005),
        ncol=4, frameon=False
    )
    plt.tight_layout(rect=[0, 0.07, 1, 1])  # 给下方图例留空间
    plt.show()

# --------------------
# 调用
# --------------------
plot_multi_param_3D_time_colored_analogous(t_vals, results, d, param_list)
