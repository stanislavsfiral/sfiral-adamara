import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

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

class GideonLaminarSystem:
    def __init__(self):
        self.R = 150.0
        self.H = 200.0
        self.px, self.py, self.pz = generate_half_points(self.R, self.H)
        
        self.thesis_x = self.px
        self.thesis_y = self.py
        self.thesis_z = self.pz
        
        self.antithesis_x = -self.px
        self.antithesis_y = -self.py
        self.antithesis_z = -self.pz

    def run_simulation(self):
        fig = plt.figure(figsize=(11, 9), facecolor='#0b0f19')
        ax = fig.add_subplot(projection='3d')
        ax.set_facecolor('#0b0f19')

        # Сфера-оболочка
        R_sphere = 280.0
        u = np.linspace(0, 2 * np.pi, 40)
        v = np.linspace(0, np.pi, 40)
        Xs = R_sphere * np.outer(np.cos(u), np.sin(v))
        Ys = R_sphere * np.outer(np.sin(u), np.sin(v))
        Zs = R_sphere * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_wireframe(Xs, Ys, Zs, color='#00d2ff', alpha=0.04, rstride=6, cstride=6)

        # Орбиты сферы и обозначения осей
        theta = np.linspace(0, 2 * np.pi, 100)
        ax.plot(R_sphere * np.cos(theta), R_sphere * np.sin(theta), np.zeros_like(theta), color='#00d2ff', alpha=0.3, linewidth=1)
        ax.plot(R_sphere * np.cos(theta), np.zeros_like(theta), R_sphere * np.sin(theta), color='#00d2ff', alpha=0.3, linewidth=1)
        ax.plot(np.zeros_like(theta), R_sphere * np.cos(theta), R_sphere * np.sin(theta), color='#00d2ff', alpha=0.3, linewidth=1)

        label_offset = R_sphere * 1.15
        ax.text(label_offset, 0, 0, "+X", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(-label_offset, 0, 0, "-X", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(0, label_offset, 0, "+Y", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(0, -label_offset, 0, "-Y", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(0, 0, label_offset, "+Z (S-верх)", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(0, 0, -label_offset, "-Z (S-низ)", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')

        # Статическая геометрия Сфирали
        ax.plot(self.thesis_x, self.thesis_y, self.thesis_z, color='#00e5ff', linewidth=2.0, alpha=0.5, label='Тезис')
        ax.plot(self.antithesis_x, self.antithesis_y, self.antithesis_z, color='#ff3366', linewidth=2.0, alpha=0.5, label='Антитезис')
        
        # Центральная точка «0» (уменьшенная)
        ax.scatter([0], [0], [0], color='#ffe600', s=35, depthshade=False, label='Центр «0» (Ламинарный переход)')

        # Динамические маркеры сигнала
        signal_thesis_plot = ax.scatter([], [], [], color='#00ffff', s=70, depthshade=False)
        signal_antithesis_plot = ax.scatter([], [], [], color='#ff0055', s=70, depthshade=False)

        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1))

        legend = ax.legend(loc='upper left', frameon=True, facecolor='#131b2e', edgecolor='#223355')
        for text in legend.get_texts():
            text.set_color('#ffffff')

        plt.title("GIDEON Core | Ламинарный встречный поток через S-переход", fontsize=13, fontweight='bold', color='#ffffff', pad=10)

        num_points = len(self.thesis_x)

        def update(frame):
            # Нелинейное замедление в центральной зоне (плавный градиент скорости)
            linear_t = (frame % 150) / 150.0
            # Синусоидальное сглаживание для имитации ламинарной деформации в S-петле
            smooth_t = (1 - np.cos(linear_t * np.pi)) / 2.0
            idx = int(smooth_t * (num_points - 1))
            
            tx = [self.thesis_x[idx]]
            ty = [self.thesis_y[idx]]
            tz = [self.thesis_z[idx]]
            
            ax_x = [self.antithesis_x[idx]]
            ax_y = [self.antithesis_y[idx]]
            ax_z = [self.antithesis_z[idx]]
            
            signal_thesis_plot._offsets3d = (tx, ty, tz)
            signal_antithesis_plot._offsets3d = (ax_x, ax_y, ax_z)
            
            return signal_thesis_plot, signal_antithesis_plot

        anim = FuncAnimation(fig, update, frames=150, interval=35, blit=False)

        print("Запуск ламинарной симуляции потока...")
        plt.show()

if __name__ == "__main__":
    system = GideonLaminarSystem()
    system.run_simulation()