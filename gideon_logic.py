import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import RadioButtons, TextBox, Button

# --- 0. ИМПОРТ МОДУЛЕЙ ПРОЕКТА GIDEON ---
try:
    from hadamard_sviral_matrix import apply_hadamard_sviral_transform
except ImportError:
    def apply_hadamard_sviral_transform(packet, mode_flag):
        return [p * (-1 if mode_flag else 1) for p in packet]

try:
    from trinary_chiral_routing import route_chiral_stream
except ImportError:
    def route_chiral_stream(stream_a, stream_b, chirality_sign):
        return [a * chirality_sign for a in stream_a], [b * chirality_sign for b in stream_b]

# --- 1. ГЕОМЕТРИЯ СФИРАЛИ ---
def generate_half_points(R=140, H=190):
    pts_x, pts_y, pts_z = [], [], []
    junctionZ = H / 5.0

    for i in range(101):
        t = i / 100.0
        angle = 2 * np.pi * t
        x = R * np.cos(angle)
        y = R * np.sin(angle)
        z = np.interp(t, [0, 1], [H, junctionZ])
        pts_x.append(x); pts_y.append(y); pts_z.append(z)

    r_s = R / 2.0
    for i in range(61):
        t = i / 60.0
        angle = np.pi * t
        x = r_s + r_s * np.cos(angle)
        y = r_s * np.sin(angle)
        z = np.interp(t, [0, 1], [junctionZ, 0])
        pts_x.append(x); pts_y.append(y); pts_z.append(z)
        
    return np.array(pts_x), np.array(pts_y), np.array(pts_z)

# --- 2. ИНТЕГРИРОВАННОЕ ЯДРО ТРОИЧНОЙ ЛОГИКИ И АДАМАРА ---
class GideonTrinaryCore:
    def __init__(self):
        self.states = [-1, 0, 1]

    def s_transition_operator(self, s1, s2):
        interaction_sum = s1 + s2
        if interaction_sum == 0 and s1 != 0:
            return -s1, -s2
        else:
            factor = 2.0 if abs(interaction_sum) > 0 else 1.0
            res1 = np.clip(s1 * factor, -1, 1)
            res2 = np.clip(s2 * factor, -1, 1)
            return int(res1), int(res2)

    def process_harmonic_stream(self, packet_a, packet_b, n_cores, mode, harmonic_axis):
        results = {}
        angle_step = 360.0 / n_cores if n_cores > 0 else 360.0
        
        encoded_a = apply_hadamard_sviral_transform(packet_a, mode != 'Single')
        encoded_b = apply_hadamard_sviral_transform(packet_b, mode != 'Single')

        mode_vector = {
            'Single': [0, 0, 0, 0, 0], 
            'Axis X': [1, -1, 0, 1, -1], 
            'Axis Y': [-1, 1, -1, 0, 1], 
            'Axis Z': [0, 0, 1, -1, 1]
        }.get(mode, [0, 0, 0, 0, 0])

        for k in range(n_cores):
            angle_k = k * angle_step
            rad_k = np.radians(angle_k)
            
            scale_n = 1.0 + (k % max(1, n_cores)) / float(max(1, n_cores))

            if harmonic_axis == 'Harmonic X':
                field_factor = np.sin(rad_k * scale_n)
            elif harmonic_axis == 'Harmonic Y':
                field_factor = np.cos(rad_k * scale_n)
            else:
                field_factor = np.sin(rad_k * scale_n) - np.cos(rad_k)

            res_a, res_b = [], []
            for i, (sa, sb) in enumerate(zip(encoded_a, encoded_b)):
                spatial_mod = int(np.round(field_factor * mode_vector[i % len(mode_vector)] * scale_n))
                mod_sb = int(np.clip(sb + spatial_mod, -1, 1))
                
                out_a, out_b = self.s_transition_operator(sa, mod_sb)
                res_a.append(out_a)
                res_b.append(out_b)
            
            chirality_sign = 1 if k % 2 == 0 else -1
            routed_a, routed_b = route_chiral_stream(res_a, res_b, chirality_sign)
                
            results[f"Ядро {k+1} ({angle_k:.0f}°):"] = (routed_a, routed_b)
            
        return results

# --- 3. ИНТЕРАКТИВНАЯ СИСТЕМА ---
class GideonInteractiveSystem:
    def __init__(self):
        self.R = 140.0
        self.H = 190.0
        px, py, pz = generate_half_points(self.R, self.H)
        
        self.px, self.py, self.pz = px, py, pz
        self.core = GideonTrinaryCore()

    def rotate_coords(self, x, y, z, angle_deg, axis):
        rad = np.radians(angle_deg)
        c, s = np.cos(rad), np.sin(rad)
        
        if axis == 'Harmonic X':
            return x, y * c - z * s, y * s + z * c
        elif axis == 'Harmonic Y':
            return x * c + z * s, y, -x * s + z * c
        else:
            return x * c - y * s, x * s + y * c, z

    def build_geometry(self, mode, n_cores, harmonic_axis):
        structures = []
        angle_step = 360.0 / n_cores if n_cores > 0 else 360.0
        
        for k in range(n_cores):
            angle = k * angle_step
            bx, by, bz = self.rotate_coords(self.px, self.py, self.pz, angle, harmonic_axis)
            
            if mode == 'Single':
                structures.append(('t1', bx, by, bz))
                structures.append(('a1', -bx, -by, -bz))
            else:
                structures.append(('t1', bx, by, bz))
                structures.append(('a1', -bx, -by, -bz))
                
                if mode == 'Axis X':
                    structures.append(('t2', bx, -by, -bz))
                    structures.append(('a2', -bx, by, bz))
                elif mode == 'Axis Y':
                    structures.append(('t2', -bx, by, -bz))
                    structures.append(('a2', bx, -by, bz))
                elif mode == 'Axis Z':
                    structures.append(('t2', -bx, -by, bz))
                    structures.append(('a2', bx, by, -bz))
                else:
                    structures.append(('t2', bx, by, bz))
                    structures.append(('a2', -bx, -by, -bz))
                    
        return structures

    def run(self):
        self.packet_1 = [1, 0, -1, 1, 0]
        self.packet_2 = [-1, 1, 0, -1, 1]

        fig = plt.figure(figsize=(16, 10), facecolor='#0b0f19')
        ax = fig.add_subplot(projection='3d')
        ax.set_facecolor('#0b0f19')

        R_sphere = 280.0
        u = np.linspace(0, 2 * np.pi, 40)
        v = np.linspace(0, np.pi, 40)
        Xs = R_sphere * np.outer(np.cos(u), np.sin(v))
        Ys = R_sphere * np.outer(np.sin(u), np.sin(v))
        Zs = R_sphere * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_wireframe(Xs, Ys, Zs, color='#00d2ff', alpha=0.04, rstride=6, cstride=6)

        theta = np.linspace(0, 2 * np.pi, 100)
        ax.plot(R_sphere * np.cos(theta), R_sphere * np.sin(theta), np.zeros_like(theta), color='#00d2ff', alpha=0.2, linewidth=1)
        ax.plot(R_sphere * np.cos(theta), np.zeros_like(theta), R_sphere * np.sin(theta), color='#00d2ff', alpha=0.2, linewidth=1)
        ax.plot(np.zeros_like(theta), R_sphere * np.cos(theta), R_sphere * np.sin(theta), color='#00d2ff', alpha=0.2, linewidth=1)

        label_offset = R_sphere * 1.15
        ax.text(label_offset, 0, 0, "+X", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(-label_offset, 0, 0, "-X", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(0, label_offset, 0, "+Y", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(0, -label_offset, 0, "-Y", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(0, 0, label_offset, "+Z (S-верх)", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')
        ax.text(0, 0, -label_offset, "-Z (S-низ)", color='#00d2ff', fontsize=11, fontweight='bold', ha='center', va='center')

        current_lines = []
        init_mode = 'Axis X'
        init_harm_axis = 'Harmonic Z'
        init_cores = 3

        def redraw(mode, n_cores, harm_axis):
            nonlocal current_lines
            for l in current_lines:
                l.remove()
            current_lines = []
            
            structs = self.build_geometry(mode, n_cores, harm_axis)
            for stype, tx, ty, tz in structs:
                if stype == 't1':
                    color, alpha = '#00e5ff', 0.6
                elif stype == 'a1':
                    color, alpha = '#ff3366', 0.6
                elif stype == 't2':
                    color, alpha = '#00ff88', 0.6
                elif stype == 'a2':
                    color, alpha = '#ff8800', 0.6
                else:
                    color, alpha = '#ffffff', 0.5
                
                l, = ax.plot(tx, ty, tz, color=color, linewidth=2.0, alpha=alpha)
                current_lines.append(l)

        redraw(init_mode, init_cores, init_harm_axis)
        ax.scatter([0], [0], [0], color='#ffe600', s=50, depthshade=False, label='Общий центр «0»')

        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1))

        title_obj = plt.suptitle("", fontsize=10, fontweight='bold', color='#ffffff', y=0.92)

        # Управление
        ax_color = '#131b2e'
        rax_mode = plt.axes([0.02, 0.45, 0.14, 0.22], facecolor=ax_color)
        radio_mode = RadioButtons(rax_mode, ('Single', 'Axis X', 'Axis Y', 'Axis Z'), active=1)
        for label in radio_mode.labels:
            label.set_color('#ffffff')
            label.set_fontsize(9)

        rax_harm = plt.axes([0.02, 0.26, 0.14, 0.16], facecolor=ax_color)
        radio_harm = RadioButtons(rax_harm, ('Harmonic X', 'Harmonic Y', 'Harmonic Z'), active=2)
        for label in radio_harm.labels:
            label.set_color('#ffffff')
            label.set_fontsize(9)

        ax_box = plt.axes([0.02, 0.20, 0.14, 0.04], facecolor='#1f2d4a')
        text_box = TextBox(ax_box, 'Лучи N: ', initial=str(init_cores), color='#ffffff', hovercolor='#2a3f6d')
        text_box.label.set_color('#ffffff')

        ax_toggle = plt.axes([0.02, 0.14, 0.14, 0.04], facecolor='#1f2d4a')
        btn_toggle = Button(ax_toggle, 'Свернуть справку', color='#1f2d4a', hovercolor='#2a3f6d')
        btn_toggle.label.set_color('#ffffff')
        btn_toggle.label.set_fontsize(9)

        # Инфо-панель
        info_bg = plt.axes([0.82, 0.14, 0.16, 0.55], facecolor='#101726')
        info_bg.set_xticks([])
        info_bg.set_yticks([])
        
        info_text = info_bg.text(0.06, 0.95, 
            "GIDEON [ADAMAR ROUTED]:\n\n"
            "1. МАТРИЦА АДАМАРА:\n"
            "Входные пакеты кодируются через модули hadamard_sviral_matrix.\n\n"
            "2. ХИРАЛЬНОСТЬ:\n"
            "Потоки проходят через trinary_chiral_routing с учетом знака витка (+/-).\n\n"
            "3. СИНХРОНИЗАЦИЯ:\n"
            "Данные динамически распределяются по всем N ядрам.", 
            color='#00e5ff', fontsize=8, va='top', ha='left', transform=info_bg.transAxes, wrap=True)

        panel_visible = True
        def toggle_panel(event):
            nonlocal panel_visible
            panel_visible = not panel_visible
            info_bg.set_visible(panel_visible)
            info_text.set_visible(panel_visible)
            btn_toggle.label.set_text('Свернуть справку' if panel_visible else 'Развернуть справку')
            fig.canvas.draw_idle()

        btn_toggle.on_clicked(toggle_panel)

        def update_scene(text_input=None):
            try:
                val = int(text_box.text)
                n_cores = val if val > 0 else 1
            except ValueError:
                n_cores = 3
            
            mode = radio_mode.value_selected
            harm_axis = radio_harm.value_selected
            
            redraw(mode, n_cores, harm_axis)
            
            stream_results = self.core.process_harmonic_stream(self.packet_1, self.packet_2, n_cores, mode, harm_axis)
            angle_step = 360.0 / n_cores
            
            preview = " | ".join([f"{k}: {v[0]}" for k, v in list(stream_results.items())[:2]])
            if n_cores > 2: preview += " ..."

            # Экранированный двойной слэш '\\circ' для устранения SyntaxWarning
            title_obj.set_text(
                r"GIDEON Core [Hadamard + Chiral] | Тип: " + f"{mode} | Ось: {harm_axis} | Ядер (N): {n_cores} ($360^\\circ / {n_cores} = {angle_step:.1f}^\\circ$)\n"
                r"Вход Пакет 1: " + f"{self.packet_1} | Пакет 2: {self.packet_2}\n"
                r"Закодированные потоки -> " + f"{preview}"
            )
            fig.canvas.draw_idle()

        radio_mode.on_clicked(lambda label: update_scene())
        radio_harm.on_clicked(lambda label: update_scene())
        text_box.on_submit(update_scene)

        update_scene()

        num_points = len(self.px)
        
        markers_t1 = ax.scatter([], [], [], color='#00ffff', s=50, depthshade=False)
        markers_a1 = ax.scatter([], [], [], color='#ff0055', s=50, depthshade=False)
        markers_t2 = ax.scatter([], [], [], color='#55ffaa', s=50, depthshade=False)
        markers_a2 = ax.scatter([], [], [], color='#ffaa00', s=50, depthshade=False)

        def update(frame):
            linear_t = (frame % 150) / 150.0
            smooth_t = (1 - np.cos(linear_t * np.pi)) / 2.0
            idx = int(smooth_t * (num_points - 1))
            
            try:
                n_cores = int(text_box.text)
                if n_cores < 1: n_cores = 1
            except ValueError:
                n_cores = 3

            mode = radio_mode.value_selected
            harm_axis = radio_harm.value_selected
            angle_step = 360.0 / n_cores

            all_t1, all_a1, all_t2, all_a2 = [], [], [], []

            for k in range(n_cores):
                angle = k * angle_step
                bx, by, bz = self.rotate_coords(self.px, self.py, self.pz, angle, harm_axis)
                
                all_t1.append([bx[idx], by[idx], bz[idx]])
                all_a1.append([-bx[idx], -by[idx], -bz[idx]])
                
                if mode != 'Single':
                    if mode == 'Axis X':
                        all_t2.append([bx[idx], -by[idx], -bz[idx]])
                        all_a2.append([-bx[idx], by[idx], bz[idx]])
                    elif mode == 'Axis Y':
                        all_t2.append([-bx[idx], by[idx], -bz[idx]])
                        all_a2.append([bx[idx], -by[idx], bz[idx]])
                    elif mode == 'Axis Z':
                        all_t2.append([-bx[idx], -by[idx], bz[idx]])
                        all_a2.append([bx[idx], by[idx], -bz[idx]])

            markers_t1._offsets3d = tuple(np.array(all_t1).T) if all_t1 else ([], [], [])
            markers_a1._offsets3d = tuple(np.array(all_a1).T) if all_a1 else ([], [], [])
            
            if mode != 'Single' and all_t2:
                markers_t2._offsets3d = tuple(np.array(all_t2).T)
                markers_a2._offsets3d = tuple(np.array(all_a2).T)
            else:
                markers_t2._offsets3d = ([], [], [])
                markers_a2._offsets3d = ([], [], [])
            
            return markers_t1, markers_a1, markers_t2, markers_a2

        anim = FuncAnimation(fig, update, frames=150, interval=35, blit=False)
        plt.show()

if __name__ == "__main__":
    system = GideonInteractiveSystem()
    system.run()