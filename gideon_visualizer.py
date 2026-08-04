import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def generate_half_points(R=150, H=200):
    pts_x, pts_y, pts_z = [], [], []
    junctionZ = H / 5.0

    # Внешний виток 1.0
    for i in range(101):
        t = i / 100.0
        angle = 2 * np.pi * t
        x = R * np.cos(angle)
        y = R * np.sin(angle)
        z = np.interp(t, [0, 1], [H, junctionZ])
        pts_x.append(x); pts_y.append(y); pts_z.append(z)

    # S-петля 0.5 (плавный вход в центр)
    r_s = R / 2.0
    for i in range(61):
        t = i / 60.0
        angle = np.pi * t
        x = r_s + r_s * np.cos(angle)
        y = r_s * np.sin(angle)
        z = np.interp(t, [0, 1], [junctionZ, 0])
        pts_x.append(x); pts_y.append(y); pts_z.append(z)
        
    return np.array(pts_x), np.array(pts_y), np.array(pts_z)

# Генерируем точки
px, py, pz = generate_half_points(R=150, H=200)

# Создаем фигуру в стиле тёмных квантовых панелей IBM Quantum
fig = plt.figure(figsize=(10, 9), facecolor='#0b0f19')
ax = fig.add_subplot(projection='3d')
ax.set_facecolor('#0b0f19')

# --- 1. Сфера в стиле квантового интерфейса (тонкие экваториальные и меридиональные кольца) ---
R_sphere = 280.0
u = np.linspace(0, 2 * np.pi, 60)
v = np.linspace(0, np.pi, 60)

# Каркас сферы с мягким голубовато-неоновым свечением (alpha)
Xs = R_sphere * np.outer(np.cos(u), np.sin(v))
Ys = R_sphere * np.outer(np.sin(u), np.sin(v))
Zs = R_sphere * np.outer(np.ones(np.size(u)), np.cos(v))
ax.plot_wireframe(Xs, Ys, Zs, color='#00d2ff', alpha=0.04, rstride=6, cstride=6)

# Добавляем классические оси сферы Блоха / квантовых орбит (экватор и основные меридианы)
theta = np.linspace(0, 2 * np.pi, 100)
# Экватор (XY)
ax.plot(R_sphere * np.cos(theta), R_sphere * np.sin(theta), np.zeros_like(theta), color='#00d2ff', alpha=0.3, linewidth=1)
# Меридиан XZ
ax.plot(R_sphere * np.cos(theta), np.zeros_like(theta), R_sphere * np.sin(theta), color='#00d2ff', alpha=0.3, linewidth=1)
# Меридиан YZ
ax.plot(np.zeros_like(theta), R_sphere * np.cos(theta), R_sphere * np.sin(theta), color='#00d2ff', alpha=0.3, linewidth=1)

# --- 2. Геометрия Сфирали ---
# Тезис (Яркий неоново-синий)
ax.plot(px, py, pz, color='#00e5ff', linewidth=3.0, label='Тезис')
# Антитезис (Яркий неоново-красный / коралловый) — инверсия координат
ax.plot(-px, -py, -pz, color='#ff3366', linewidth=3.0, label='Антитезис (Инверсия)')

# Центральная точка «0» (уменьшенная и аккуратная)
ax.scatter([0], [0], [0], color='#ffe600', s=70, depthshade=False, label='Центр «0» (Инверсия)')

# --- 3. Настройка окружения ---
ax.set_axis_off()
ax.set_box_aspect((1, 1, 1))

# Легенда с адаптированным под темный стиль текстом
legend = ax.legend(loc='upper left', frameon=True, facecolor='#131b2e', edgecolor='#223355')
for text in legend.get_texts():
    text.set_color('#ffffff')

plt.title("GIDEON: Сфираль в квантовой сфере", fontsize=14, fontweight='bold', color='#ffffff', pad=10)
print("Запуск визуализации в стиле квантового интерфейса...")
plt.show()