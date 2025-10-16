# -*- coding: utf-8 -*-
import numpy as onp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.integrate import solve_ivp

import pennylane as qml
from pennylane import numpy as np   # pennylane 兼容

# --------------------
# 基础设置
# --------------------
np.random.seed(7)
n_qubits, depth = 6, 3
dev = qml.device("default.qubit", wires=n_qubits)

N = 20
t_vals = np.linspace(0, 1, N)
theta  = np.random.uniform(0, np.pi, size=(depth, n_qubits, 3))

d = 6
lamba = 1e-3
I_d = np.eye(d)

# --------------------
# ODE 系统
# --------------------
def generate_A(d):
    A = -np.eye(d) * 2.0
    for i in range(d - 1):
        A[i, i + 1] = 1
        A[i + 1, i] = -1
    return A

A = generate_A(d)

def f_vec(t):  # 同相正弦激励
    return np.array([np.sin(2*np.pi*t) for _ in range(d)])

x0 = np.linspace(1.0, 0.0, d)

# --------------------
# PQC 核
# --------------------
def PQC(t, theta):
    for L in range(depth):
        for i in range(n_qubits):
            qml.RZ(theta[L, i, 0]*t, wires=i)
            qml.RX(theta[L, i, 1]*t, wires=i)
            qml.RZ(theta[L, i, 2]*t, wires=i)
        for i in range(n_qubits-1):
            qml.CNOT([i, i+1])

@qml.qnode(dev)
def quantum_kernel(t1, t2, theta):
    PQC(t1, theta)
    qml.adjoint(PQC)(t2, theta)
    return qml.probs(wires=0)

def K(t1, t2, theta): return quantum_kernel(t1, t2, theta)[0]
def k_vec(t, t_vals, theta): return np.array([K(t, tj, theta) for tj in t_vals])
def dk_dt(t, t_vals, theta, eps=1e-3):
    return (k_vec(t+eps, t_vals, theta) - k_vec(t-eps, t_vals, theta)) / (2*eps)

def kron_vT(v): return np.kron(I_d, v.reshape(1, -1))   # (d, dN)
def kron_v(v):  return np.kron(I_d, v.reshape(-1, 1))   # (dN, d)

def get_D_matrix(theta):
    D = np.zeros((d*N, d*N))
    for t in t_vals:
        k  = k_vec(t, t_vals, theta)
        dk = dk_dt(t, t_vals, theta)
        Dt = kron_vT(dk) - A @ kron_vT(k)
        D += Dt.T @ Dt
    k0 = k_vec(0.0, t_vals, theta)
    D += np.kron(I_d, np.outer(k0, k0))
    return D

def get_R_vector(theta):
    R = np.zeros((d*N,))
    for t in t_vals:
        k  = k_vec(t, t_vals, theta)
        dk = dk_dt(t, t_vals, theta)
        Dt = kron_vT(dk) - A @ kron_vT(k)
        R += (Dt.T @ f_vec(t)).flatten()
    R += (kron_v(k_vec(0.0, t_vals, theta)) @ x0).flatten()
    return R

def get_K_block(theta):
    K_core = np.array([[K(ti, tj, theta) for tj in t_vals] for ti in t_vals])
    return np.kron(I_d, K_core)

# 解近似系数
D = get_D_matrix(theta)
R = get_R_vector(theta)
K_blk = get_K_block(theta)
alpha = np.linalg.solve(D + lamba*K_blk, R)

def x_hat(t, t_vals, alpha, theta):
    k_t = k_vec(t, t_vals, theta)
    return (kron_vT(k_t) @ alpha).reshape(-1)

# --------------------
# 计算解
# --------------------
def rhs(t, x): return A @ x + f_vec(t)
t_dense = np.linspace(0, 1, 200)
true_sol   = solve_ivp(rhs, (0,1), x0, t_eval=t_dense).y.T
approx_sol = np.array([x_hat(t, t_vals, alpha, theta) for t in t_dense])
phi_true, phi_approx = true_sol[:,0], approx_sol[:,0]  # 滚转角

# --------------------
# 3D 渲染工具（机身沿 x 轴，滚转绕 x）
# --------------------
def _normalize(v):
    v = onp.asarray(v, float)
    n = onp.linalg.norm(v, axis=-1, keepdims=True) + 1e-12
    return v / n

def _lambert(base_rgb, normal, light=(0.3,0.5,0.8), ka=0.28, kd=0.9, gamma=1.0):
    n = _normalize(normal); l = _normalize(onp.array(light))
    I = ka + kd*onp.maximum(onp.dot(n, l), 0.0)
    I = onp.clip(I, 0, 1)**gamma
    return onp.clip(onp.array(base_rgb)*I, 0, 1)

def _rotate(P, R):  # P:(...,3)
    return (R @ P.reshape(-1,3).T).T.reshape(P.shape)

def R_x(phi):
    c, s = onp.cos(phi), onp.sin(phi)
    return onp.array([[1,0,0],[0,c,-s],[0,s,c]])

def set_equal(ax, lim=2.3):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1,1,1])

# --- 机身（沿 x 轴） ---
def fuselage_surface_x(ax, phi, color, R=None, r=0.12, L=4.0, nose_len=0.55,
                       n_theta=60, n_x=60, light=(0.3,0.5,0.8), alpha=0.9,
                       wire=False, wire_stride=2, wire_alpha=0.08):
    """圆柱主段 + 机头锥段，轴向 x；支持可选线框显示"""
    if R is None: 
        R = R_x(phi)

    # 圆柱：x ∈ [-L/2, L/2 - nose_len]
    x1 = onp.linspace(-L/2, L/2 - nose_len, n_x)
    th = onp.linspace(0, 2*onp.pi, n_theta)
    Th1, X1 = onp.meshgrid(th, x1, indexing='xy')
    Y1 = r*onp.cos(Th1); Z1 = r*onp.sin(Th1)
    P1 = onp.stack([X1, Y1, Z1], axis=-1)
    P1r = _rotate(P1, R)
    N1 = onp.stack([onp.zeros_like(Th1), onp.cos(Th1), onp.sin(Th1)], axis=-1)
    N1r = _rotate(N1, R)

    # 机头锥：x ∈ [L/2 - nose_len, L/2]
    x2 = onp.linspace(L/2 - nose_len, L/2, max(8, n_x//3))
    Th2, X2 = onp.meshgrid(th, x2, indexing='xy')
    r0 = r; drdx = -r0/nose_len
    R2 = r0*(L/2 - X2)/nose_len
    Y2 = R2*onp.cos(Th2); Z2 = R2*onp.sin(Th2)
    P2 = onp.stack([X2, Y2, Z2], axis=-1)
    P2r = _rotate(P2, R)[1:,...]   # 去掉与圆柱连接的第一行

    dP_dth = onp.stack([onp.zeros_like(Th2), -R2*onp.sin(Th2), R2*onp.cos(Th2)], axis=-1)
    dP_dx  = onp.stack([onp.ones_like(Th2),  drdx*onp.cos(Th2), drdx*onp.sin(Th2)], axis=-1)
    N2 = onp.cross(dP_dth, dP_dx)
    N2r = _rotate(N2, R)[1:,...]

    # 合并
    Pr  = onp.concatenate([P1r, P2r], axis=0)
    Nr  = onp.concatenate([N1r, N2r], axis=0)
    Xr, Yr, Zr = Pr[...,0], Pr[...,1], Pr[...,2]

    # Lambert 行着色
    facecols = onp.empty(Xr.shape + (3,), float)
    base = onp.array(color)
    for i in range(Xr.shape[0]):
        n_mean = _normalize(Nr[i].mean(axis=0))
        facecols[i,:,:] = _lambert(base, n_mean, light)

    # 表面 +（可选）线框
    ax.plot_surface(Xr, Yr, Zr,
                    rstride=1, cstride=1,
                    facecolors=facecols,
                    edgecolor=(0,0,0,0.08),
                    linewidth=0.25, antialiased=True,
                    shade=False, alpha=alpha)

    if wire:
        ax.plot_wireframe(Xr, Yr, Zr,
                          rstride=wire_stride, cstride=wire_stride,
                          color=(0,0,0,wire_alpha), linewidth=0.3)

# --- 机翼/尾翼（定义在机体坐标，后统一 R_x(phi) 旋转） ---
def wing_polys_x(span=2.8, c_root=0.9, c_tip=0.4, sweep=0.15, x0=0.0, z0=0.0):
    """
    截锥主翼： chord 沿 x，span 沿 y；x0 为根部前缘位置（近似），z0 为高度
    返回左右两片多边形（各 4 顶点）
    """
    # 根部：[-c_root/2, +c_root/2]；翼尖：[-c_tip/2, +c_tip/2]，并前缘前掠 sweep
    left  = onp.array([
        [x0 - c_tip/2 + sweep, -span/2, z0],
        [x0 + c_tip/2 + sweep, -span/2, z0],
        [x0 + c_root/2,         0.0,    z0],
        [x0 - c_root/2,         0.0,    z0],
    ])
    right = onp.array([
        [x0 - c_root/2,         0.0,    z0],
        [x0 + c_root/2,         0.0,    z0],
        [x0 + c_tip/2 + sweep,  +span/2,z0],
        [x0 - c_tip/2 + sweep,  +span/2,z0],
    ])
    return [left, right]

def tail_polys_x(x_tail=-1.7, hspan=1.2, hchord=0.45, vheight=0.55, vchord=0.18, z0=0.0):
    # 水平尾翼（矩形）
    horiz = onp.array([
        [x_tail - hchord/2, -hspan/2, z0],
        [x_tail + hchord/2, -hspan/2, z0],
        [x_tail + hchord/2, +hspan/2, z0],
        [x_tail - hchord/2, +hspan/2, z0],
    ])
    # 垂直尾翼（竖直矩形）
    vert = onp.array([
        [x_tail - vchord/2, 0.0, 0.0],
        [x_tail + vchord/2, 0.0, 0.0],
        [x_tail + vchord/2, 0.0, vheight],
        [x_tail - vchord/2, 0.0, vheight],
    ])
    return [horiz], [vert]

def add_poly(ax, verts, R, base_rgb, light=(0.3,0.5,0.8), alpha=0.95, lw=0.45):
    P = _rotate(verts, R)
    n = onp.cross(P[1]-P[0], P[2]-P[0])
    col = _lambert(base_rgb, n, light)
    poly = Poly3DCollection([P], facecolor=col, edgecolor=(0,0,0,0.28),
                            linewidths=lw, antialiased=True, alpha=alpha)
    ax.add_collection3d(poly)

# --- 棋盘格地面（增强 3D 感） ---
def add_ground(ax, size=2.6, step=0.4, z=-1.8):
    # 网格坐标
    ys = onp.arange(-size, size + step, step)
    xs = onp.arange(-size, size + step, step)
    X, Y = onp.meshgrid(xs, ys, indexing='xy')  # X, Y -> (H, W)
    Z = onp.full_like(X, z, dtype=float)

    # 棋盘格掩码
    mask = ((onp.floor((X + size) / step) + onp.floor((Y + size) / step)) % 2) == 0  # (H,W)

    # 两种 RGBA 颜色
    c1 = onp.array([0.95, 0.95, 0.98, 0.50], dtype=float)
    c2 = onp.array([0.90, 0.90, 0.94, 0.35], dtype=float)

    # 关键：给 mask 加通道维度，得到 (H,W,4)
    colors = onp.where(mask[..., None], c1, c2)

    ax.plot_surface(
        X, Y, Z,
        facecolors=colors, rstride=1, cstride=1,
        edgecolor=(0, 0, 0, 0.06), linewidth=0.2,
        antialiased=True, shade=False
    )


# --- 在机身中心线上加「彩色点」 ---
def add_centerline_dots(ax, phi, cmap='cool', n=12, L=4.0, z0=0.0):
    xs = onp.linspace(-L/2+0.2, L/2-0.2, n)
    pts = onp.stack([xs, onp.zeros_like(xs), onp.full_like(xs, z0)], axis=-1)
    pts = _rotate(pts, R_x(phi))
    ax.scatter(pts[:,0], pts[:,1], pts[:,2], c=onp.linspace(0,1,n),
               cmap=cmap, s=10, depthshade=False, alpha=0.95)

def draw_aircraft(ax, phi, base_rgb=(0.25,0.47,0.85), theme='rk'):
    R = R_x(phi)
    # 机身
    fuselage_surface_x(ax, phi, base_rgb, R=R, r=0.12, L=4.0, nose_len=0.55,
                       n_theta=60, n_x=60, light=(0.35,0.55,0.85), alpha=0.90, wire=True)
    # 主翼（稍微高一点 z0 以免穿插）
    for poly in wing_polys_x(span=2.8, c_root=0.9, c_tip=0.40, sweep=0.12, x0=0.0, z0=0.02):
        add_poly(ax, poly, R, base_rgb, alpha=0.96)
    # 尾翼
    H, V = tail_polys_x(x_tail=-1.7, hspan=1.25, hchord=0.48, vheight=0.55, vchord=0.20, z0=0.02)
    for poly in H+V:
        add_poly(ax, poly, R, base_rgb, alpha=0.96)

    # 机身彩色点（区分 RK/PQC 的 colormap）
    if theme == 'rk':
        add_centerline_dots(ax, phi, cmap='winter', n=12)
    else:
        add_centerline_dots(ax, phi, cmap='plasma', n=12)

# --------------------
# 布局与配色（冷色=RK45；暖色=PQC）
# --------------------
plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 300,
    "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12,
})

frame_times = [0.0, 0.2, 0.4, 0.6, 1.0]
idxs = [onp.argmin(onp.abs(onp.asarray(t_dense)-t)) for t in frame_times]

rk_color  = onp.array([0.32, 0.58, 0.95])  # 冷：亮蓝
pqc_color = onp.array([0.90, 0.45, 0.20])  # 暖：橙红

fig, axes = plt.subplots(2, len(frame_times), figsize=(2.9*len(frame_times), 5.8),
                         subplot_kw={'projection': '3d'})

for j, idx in enumerate(idxs):
    # --- 上排：RK45 ---
    ax = axes[0, j]
    ax.set_axis_off(); set_equal(ax, lim=2.3); ax.view_init(elev=18, azim=-60)
    add_ground(ax, size=2.6, step=0.4, z=-1.8)
    draw_aircraft(ax, phi_true[idx], base_rgb=rk_color, theme='rk')
    ax.text2D(0.5, 1.02, f"t = {t_dense[idx]:.1f} s", transform=ax.transAxes,
              ha='center', va='bottom', color='0.25')
    if j == 0:
        ax.text2D(-0.08, 0.5, "RK45", transform=ax.transAxes, rotation=90,
                  ha='center', va='center', fontsize=12, color='0.25')

    # --- 下排：PQC ---
    ax2 = axes[1, j]
    ax2.set_axis_off(); set_equal(ax2, lim=2.3); ax2.view_init(elev=18, azim=-60)
    add_ground(ax2, size=2.6, step=0.4, z=-1.8)
    draw_aircraft(ax2, phi_approx[idx], base_rgb=pqc_color, theme='pqc')
    if j == 0:
        ax2.text2D(-0.08, 0.5, "PQC", transform=ax2.transAxes, rotation=90,
                   ha='center', va='center', fontsize=12, color='0.25')

plt.suptitle("Aircraft Roll Dynamics — RK45 vs Kernel Approximation\n(d=6, n_qubits=6)",
             y=0.98, fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# 导出（期刊排版建议矢量）：
# plt.savefig("aircraft_roll_compare.pdf", bbox_inches="tight")
