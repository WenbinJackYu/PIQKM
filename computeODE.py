import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.ticker import AutoMinorLocator
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D

# --------------------
# 参数设置
# --------------------
n_qubits = 6
dev = qml.device("default.qubit", wires=n_qubits)

# 时间采样点
N = 20
t_vals = np.linspace(0, 1, N)

# 初始 PQC 参数
depth = 3
theta = np.random.uniform(0, np.pi, size=(depth, n_qubits, 3))

# 系统维度
d = 6

# 正则项
lamba = 0.001

# --------------------
# PQC 电路与核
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
# 线性系统 dx/dt = A x + f(t)
# --------------------
def generate_A(d):
    A = -np.eye(d) * 2
    for i in range(d - 1):
        A[i, i + 1] = 1
        A[i + 1, i] = -1
    return A

A = generate_A(d)

def f_vec(t):
    return np.array([np.sin(2 * np.pi * t) for _ in range(d)])

x0 = np.linspace(1.0, 0.0, d)
I_d = np.eye(d)
N = len(t_vals)

def kron_vT(v):  # (d, dN)
    return np.kron(I_d, v.reshape(1, -1))

def kron_v(v):   # (dN, 1)
    return np.kron(I_d, v.reshape(-1, 1))

# --------------------
# 构造 D, R, K, F
# --------------------
def get_D_matrix(theta):
    D_mat = np.zeros((d * N, d * N))
    for t in t_vals:
        k_t = k_vec(t, t_vals, theta)
        dk_t = dk_dt(t, t_vals, theta)
        D_t = kron_vT(dk_t) - A @ kron_vT(k_t)
        D_mat += D_t.T @ D_t
    k0 = k_vec(0.0, t_vals, theta)
    D_mat += np.kron(I_d, np.outer(k0, k0))
    return D_mat

def get_R_vector(theta):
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

def get_F_scalar():
    F = 0
    for t in t_vals:
        f_t = f_vec(t)
        F += (f_t.T @ f_t).item()
    F += (x0.T @ x0).item()
    return F

# 预计算
D = get_D_matrix(theta)
R = get_R_vector(theta)
K_blk = get_K_block(theta)
F_scalar = get_F_scalar()

# --------------------
# 解 (D + λK) α = R
# --------------------
alpha = np.linalg.solve(D + lamba * K_blk, R)

def x_hat(t, t_vals, alpha, theta):
    k_t = k_vec(t, t_vals, theta)
    return (np.kron(I_d, k_t) @ alpha).reshape(-1)

# 真实解
def rhs(t, x):
    return A @ x + f_vec(t)

sol = solve_ivp(rhs, t_span=(0, 1), y0=x0, t_eval=t_vals)
true_sol = sol.y.T
approx_sol = np.array([x_hat(t, t_vals, alpha, theta) for t in t_vals])

print("D shape:", D.shape)
print("R shape:", R.shape)
print("K shape:", K_blk.shape)
print("F scalar:", F_scalar)

# --------------------
# Nature-like 主题
# --------------------
def _apply_nature_theme(ax):
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.grid(True, which="major", linewidth=0.6, alpha=0.25)
    ax.grid(True, which="minor", linewidth=0.3, alpha=0.15)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

# --------------------
# 无物理标签可视化（保留；图5已升级）
# --------------------
def get_state_labels(d):
    return [rf"$x_{{{i+1}}}$" for i in range(d)]

def plot_all_visualizations(t_vals, true_sol, approx_sol, d):
    labels = get_state_labels(d)
    style_true   = {'linestyle': '-',  'marker': 'o', 'markersize': 4, 'markevery': 1}
    style_kernel = {'linestyle': '--', 'marker': '^', 'markersize': 4, 'markevery': 1}

    # 图1：整体对比
    plt.figure(figsize=(12, 5))
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for i in range(d):
        color = color_cycle[i % len(color_cycle)]
        plt.plot(t_vals, true_sol[:, i], color=color, **style_true, label=rf"True {labels[i]}")
        plt.plot(t_vals, approx_sol[:, i], color=color, **style_kernel, label=rf"Kernel {labels[i]}")
    plt.title("1 True vs Kernel Approximation: All States")
    plt.xlabel("Time $t$")
    plt.ylabel("$x(t)$")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 图5：绝对误差（半透明阴影+轮廓线），横轴从0开始
    plt.figure(figsize=(10, 4))
    ax = plt.gca()
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    order = np.argsort([np.mean(np.abs(true_sol[:, i] - approx_sol[:, i])) for i in range(d)])
    handles = []
    for i in order:
        err = np.abs(true_sol[:, i] - approx_sol[:, i])
        c = colors[i % len(colors)]
        ax.fill_between(t_vals, 0.0, err, facecolor=c, alpha=0.22, linewidth=0)
        line = ax.plot(t_vals, err, color=c, linewidth=1.6, label=rf"$x_{{{i+1}}}$")[0]
        handles.append(line)
    _apply_nature_theme(ax)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Absolute Error")
    ax.set_title("5 Absolute Error in States (Shaded Overlays)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=float(t_vals[0]), right=float(t_vals[-1]))  # 横轴从0开始
    ax.legend(handles=handles, ncol=min(6, d), frameon=False, loc="upper left")
    plt.tight_layout()
    plt.show()

# --------------------
# 物理含义可视化（图3/图5为Nature风）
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

def plot_all_visualizations_physics(t_vals, true_sol, approx_sol, d):
    labels = get_state_labels_physics(d)

    style_true   = {'linestyle': '-',  'marker': 'o', 'markersize': 5, 'markevery': 1}
    style_kernel = {'linestyle': '--', 'marker': '^', 'markersize': 5, 'markevery': 1}

    # 图0：角度/角速度对比
    angle_labels = ["φ", "θ", "ψ"]
    rate_labels  = ["$\dot{φ}$", "$\dot{θ}$", "$\dot{ψ}$"]
    num_pairs = d // 2
    for i in range(num_pairs):
        idx_angle = 2 * i
        idx_rate  = 2 * i + 1
        angle_label = angle_labels[i]
        rate_label  = rate_labels[i]
        plt.figure(figsize=(10, 4))
        plt.plot(t_vals, true_sol[:, idx_angle], color='b', **style_true,
                 label=rf"True $x_{{{idx_angle+1}}}$ ({angle_label})")
        plt.plot(t_vals, true_sol[:, idx_rate], color='g', **style_true,
                 label=rf"True $x_{{{idx_rate+1}}}$ ({rate_label})")
        plt.plot(t_vals, approx_sol[:, idx_angle], color='b', **style_kernel,
                 label=rf"Approx $x_{{{idx_angle+1}}}$ ({angle_label})")
        plt.plot(t_vals, approx_sol[:, idx_rate], color='g', **style_kernel,
                 label=rf"Approx $x_{{{idx_rate+1}}}$ ({rate_label})")
        plt.title("0 Comparison: True vs PQC-based Approx Solution")
        plt.xlabel("Time $t$")
        plt.ylabel("$x(t)$")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # 图1：所有变量对比
    plt.figure(figsize=(12, 5))
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for i in range(d):
        color = color_cycle[i % len(color_cycle)]
        plt.plot(t_vals, true_sol[:, i], color=color, **style_true, label=labels[i])
        plt.plot(t_vals, approx_sol[:, i], color=color, **style_kernel)
    plt.title("1 True vs Kernel Approximation: All States")
    plt.xlabel("Time $t$")
    plt.ylabel("$x(t)$")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 图2：相图
    for i in range(0, min(d - 1, 5), 2):
        plt.figure(figsize=(6, 5))
        plt.plot(true_sol[:, i], true_sol[:, i+1], color='b', **style_true, label="True Trajectory")
        plt.plot(approx_sol[:, i], approx_sol[:, i+1], color='g', **style_kernel, label="Kernel Trajectory")
        plt.xlabel(labels[i])
        plt.ylabel(labels[i+1])
        plt.title(f"2 Phase Portrait: {labels[i]} vs {labels[i+1]}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # 图3：每变量独立子图（同色散点 + 轻微横向错位 + 淡色/透明连线 + 白色描边）
    ncols = 3
    nrows = (d + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.7 * nrows), sharex=True)

    # 纯 Python 展平（避免 qml.numpy 把 Axes 包装成 tensor）
    try:
        axs = list(axs.flat)
    except AttributeError:
        axs = [axs]

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    # 轻微时间错位（仅显示，不改数据）
    if len(t_vals) > 1:
        dt = float(t_vals[1] - t_vals[0])
    else:
        dt = 0.05
    delta = 0.25 * dt

    for i in range(d):
        ax = axs[i]
        c = colors[i % len(colors)]

        # 淡色/略透明的连线（与图例线型一致：True 实线；Kernel 虚线）
        ax.plot(t_vals - 0.5 * delta, true_sol[:, i], color=c, alpha=0.35, linewidth=1.0, zorder=1, linestyle='-')
        ax.plot(t_vals + 0.5 * delta, approx_sol[:, i], color=c, alpha=0.35, linewidth=1.0, zorder=1, linestyle='--')

        # 彩色散点（白色描边提升对比）
        sc_true = ax.scatter(t_vals - 0.5 * delta, true_sol[:, i], s=22, marker='o',
                             facecolors=c, edgecolors='white', linewidths=0.8, alpha=0.9, zorder=3, label="True")
        sc_kernel = ax.scatter(t_vals + 0.5 * delta, approx_sol[:, i], s=22, marker='^',
                               facecolors=c, edgecolors='white', linewidths=0.8, alpha=0.85, zorder=3, label="Kernel")
        sc_true.set_path_effects([pe.withStroke(linewidth=1.2, foreground="white")])
        sc_kernel.set_path_effects([pe.withStroke(linewidth=1.2, foreground="white")])

        _apply_nature_theme(ax)
        ax.set_ylabel(labels[i])
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("Time $t$")
        if (i % ncols) != 0:
            ax.set_yticklabels([])

    # 删除空子图
    for j in range(d, len(axs)):
        fig.delaxes(axs[j])

    fig.suptitle("3 State-wise Comparison", fontsize=13)

    # === 关键修改：图例移到下方，并显示线型 + 点型 ===
    legend_handles = [
        Line2D([0], [0], color='k', linestyle='-',  marker='o', markersize=6, linewidth=1.2, label='True'),
        Line2D([0], [0], color='k', linestyle='--', marker='^', markersize=6, linewidth=1.2, label='Kernel'),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center", bbox_to_anchor=(0.5, -0.02),
        ncol=2, frameon=False
    )
    # 给底部图例留空间（比默认更充裕，适配 LaTeX）
    plt.tight_layout(rect=[0, 0.08, 1, 0.97])
    # 若导出仍有遮挡，可再加一行（或改更大的 bottom 值）：
    # fig.subplots_adjust(bottom=0.18)
    plt.show()

    # 图4：3D 轨迹
    for i in range(num_pairs):
        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection="3d")
        x_angle = 2 * i
        x_rate  = 2 * i + 1
        ax.plot(true_sol[:, x_angle], true_sol[:, x_rate], t_vals, color='b', **style_true, label="True")
        ax.plot(approx_sol[:, x_angle], approx_sol[:, x_rate], t_vals, color='g', **style_kernel, label="Kernel")
        ax.set_xlabel(labels[x_angle])
        ax.set_ylabel(labels[x_rate])
        ax.set_zlabel("Time $t$")
        ax.set_title(f"4 3D Trajectory: ({labels[x_angle]}, {labels[x_rate]}, t)")
        ax.legend()
        plt.tight_layout()
        plt.show()

    # 图5：绝对误差（半透明阴影+轮廓线），横轴从0开始
    plt.figure(figsize=(10, 4))
    ax = plt.gca()
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    order = np.argsort([np.mean(np.abs(true_sol[:, i] - approx_sol[:, i])) for i in range(d)])
    handles = []
    for i in order:
        err = np.abs(true_sol[:, i] - approx_sol[:, i])
        c = colors[i % len(colors)]
        ax.fill_between(t_vals, 0.0, err, facecolor=c, alpha=0.22, linewidth=0)
        line = ax.plot(t_vals, err, color=c, linewidth=1.6, label=rf"$x_{{{i+1}}}$")[0]
        handles.append(line)
    _apply_nature_theme(ax)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Absolute Error")
    ax.set_title("5 Absolute Error in States (Shaded Overlays)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=float(t_vals[0]), right=float(t_vals[-1]))  # 横轴从0开始
    ax.legend(handles=handles, ncol=min(6, d), frameon=False, loc="upper left")
    plt.tight_layout()
    plt.show()

    # 图6：每对子系统误差
    for i in range(num_pairs):
        idx1 = 2 * i
        idx2 = 2 * i + 1
        plt.figure(figsize=(8, 4))
        error1 = np.abs(true_sol[:, idx1] - approx_sol[:, idx1])
        error2 = np.abs(true_sol[:, idx2] - approx_sol[:, idx2])
        plt.plot(t_vals, error1, 'b-', label=f"|True {labels[idx1]} - Kernel {labels[idx1]}|")
        plt.plot(t_vals, error2, 'g-', label=f"|True {labels[idx2]} - Kernel {labels[idx2]}|")
        plt.xlabel("Time $t$")
        plt.ylabel("Absolute Error")
        plt.title(f"6 Absolute Error: {labels[idx1]} & {labels[idx2]}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

# --------------------
# 运行可视化
# --------------------
# plot_all_visualizations(t_vals, true_sol, approx_sol, d)   # 无物理意义，d 任意
plot_all_visualizations_physics(t_vals, true_sol, approx_sol, d)  # 物理可视化，d=2/4/6
