# -*- coding: utf-8 -*-
"""
Truss Solver GUI — Fixed embedded truss view (before + after deformation).
Fixes applied:
  1. plt.close(fig) removed from plot_truss() — was destroying figure before Tkinter rendered it
  2. plot_frame given proper row/column weight so the canvas expands
  3. plot_truss() called on startup so the canvas is never blank
  4. frm grid weights set so the plot area grows with the window
  5. root.update() called after packing canvas to force a Tkinter layout pass
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")          # must be set before importing pyplot
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# -------------------------
# Data classes
# -------------------------
class Joint:
    def __init__(self, id, x, y, support_x=False, support_y=False):
        self.id = str(id)
        self.x = float(x)
        self.y = float(y)
        self.support_x = bool(support_x)
        self.support_y = bool(support_y)
        self.load_x = 0.0
        self.load_y = 0.0
        self.reaction_x = None
        self.reaction_y = None

    def set_load(self, fx=0.0, fy=0.0):
        self.load_x = float(fx)
        self.load_y = float(fy)


class Member:
    def __init__(self, id, start, end, E=210e9, A=1e-4):
        self.id = str(id)
        self.start = start
        self.end = end
        self.E = float(E)
        self.A = float(A)

    def length(self):
        dx = self.end.x - self.start.x
        dy = self.end.y - self.start.y
        return np.hypot(dx, dy)

    def direction_cosines(self):
        L = self.length()
        dx = self.end.x - self.start.x
        dy = self.end.y - self.start.y
        return dx / L, dy / L

    def axial_stiffness(self):
        return self.E * self.A / self.length()


# -------------------------
# Truss solver (stiffness)
# -------------------------
class Truss:
    def __init__(self):
        self.joints = []
        self.members = []

    def add_joint(self, joint):
        self.joints.append(joint)

    def add_member(self, member):
        self.members.append(member)

    def ndof(self):
        return 2 * len(self.joints)

    def global_dof_index(self, joint_index):
        return 2 * joint_index, 2 * joint_index + 1

    def assemble_stiffness(self):
        n = self.ndof()
        K = np.zeros((n, n))
        for m in self.members:
            k_local = m.axial_stiffness()
            c, s = m.direction_cosines()
            k = k_local * np.array([
                [ c*c,  c*s, -c*c, -c*s],
                [ c*s,  s*s, -c*s, -s*s],
                [-c*c, -c*s,  c*c,  c*s],
                [-c*s, -s*s,  c*s,  s*s]
            ])
            i = self.joints.index(m.start)
            j = self.joints.index(m.end)
            dofs = [self.global_dof_index(i)[0], self.global_dof_index(i)[1],
                    self.global_dof_index(j)[0], self.global_dof_index(j)[1]]
            for a in range(4):
                for b in range(4):
                    K[dofs[a], dofs[b]] += k[a, b]
        return K

    def assemble_load_vector(self):
        n = self.ndof()
        F = np.zeros(n)
        for idx, joint in enumerate(self.joints):
            ux, uy = self.global_dof_index(idx)
            F[ux] = joint.load_x
            F[uy] = joint.load_y
        return F

    def apply_supports(self, K, F):
        constrained = []
        for idx, joint in enumerate(self.joints):
            ux, uy = self.global_dof_index(idx)
            if joint.support_x:
                constrained.append(ux)
            if joint.support_y:
                constrained.append(uy)
        constrained = sorted(set(constrained))
        free_dofs = [i for i in range(self.ndof()) if i not in constrained]
        K_ff = K[np.ix_(free_dofs, free_dofs)]
        F_f = F[free_dofs]
        return K_ff, F_f, free_dofs, constrained

    def solve_stiffness(self):
        K = self.assemble_stiffness()
        F = self.assemble_load_vector()
        K_ff, F_f, free_dofs, constrained = self.apply_supports(K, F)
        if K_ff.size == 0:
            raise ValueError("No free degrees of freedom to solve.")
        u_f = np.linalg.solve(K_ff, F_f)
        u = np.zeros(self.ndof())
        for i, dof in enumerate(free_dofs):
            u[dof] = u_f[i]
        self.displacements = u.reshape((-1, 2))

        self.member_forces = []
        for m in self.members:
            i = self.joints.index(m.start)
            j = self.joints.index(m.end)
            ux_i, uy_i = self.displacements[i]
            ux_j, uy_j = self.displacements[j]
            c, s = m.direction_cosines()
            delta = (ux_j - ux_i) * c + (uy_j - uy_i) * s
            N = m.E * m.A / m.length() * delta
            self.member_forces.append((m.id, N))

        self.reactions = self.compute_reactions(K, u, F)

        for idx, joint in enumerate(self.joints):
            rx_val = self.reactions.get((joint.id, 'x'), None)
            ry_val = self.reactions.get((joint.id, 'y'), None)
            if joint.support_x and rx_val is not None:
                joint.reaction_x = rx_val
            if joint.support_y and ry_val is not None:
                joint.reaction_y = ry_val

        return self.displacements, self.member_forces

    def compute_reactions(self, K, u, F):
        R_full = K.dot(u) - F
        reactions = {}
        for idx, joint in enumerate(self.joints):
            dof_x, dof_y = self.global_dof_index(idx)
            if joint.support_x:
                reactions[(joint.id, 'x')] = float(R_full[dof_x])
            if joint.support_y:
                reactions[(joint.id, 'y')] = float(R_full[dof_y])
        return reactions

    def solve_method_of_joints(self):
        m_count = len(self.members)
        j_count = len(self.joints)
        if m_count == 0 or j_count == 0:
            raise ValueError("No members or joints defined.")

        K = self.assemble_stiffness()
        F = self.assemble_load_vector()
        K_ff, F_f, free_dofs, constrained = self.apply_supports(K, F)
        if K_ff.size == 0:
            raise ValueError("No free degrees of freedom to solve.")
        u_f = np.linalg.solve(K_ff, F_f)
        u = np.zeros(self.ndof())
        for i, dof in enumerate(free_dofs):
            u[dof] = u_f[i]
        auto_reactions = self.compute_reactions(K, u, F)

        for idx, joint in enumerate(self.joints):
            rx_val = auto_reactions.get((joint.id, 'x'), None)
            ry_val = auto_reactions.get((joint.id, 'y'), None)
            if joint.support_x and rx_val is not None:
                joint.reaction_x = rx_val
            if joint.support_y and ry_val is not None:
                joint.reaction_y = ry_val

        A = np.zeros((2 * j_count, m_count))
        b = np.zeros(2 * j_count)

        for ji, joint in enumerate(self.joints):
            row_fx = 2 * ji
            row_fy = 2 * ji + 1
            for mi, m in enumerate(self.members):
                c, s = m.direction_cosines()
                if m.start is joint:
                    A[row_fx, mi] += c
                    A[row_fy, mi] += s
                elif m.end is joint:
                    A[row_fx, mi] -= c
                    A[row_fy, mi] -= s
            b[row_fx] = -joint.load_x
            b[row_fy] = -joint.load_y
            if joint.reaction_x is not None:
                b[row_fx] -= joint.reaction_x
            if joint.reaction_y is not None:
                b[row_fy] -= joint.reaction_y

        rank = np.linalg.matrix_rank(A)
        if rank < min(A.shape):
            x, residuals, rnk, s = np.linalg.lstsq(A, b, rcond=None)
            status = f"Least-squares solution (rank {rnk}). Residual norm {np.sqrt(np.sum((A.dot(x)-b)**2)):.3e}"
        else:
            if A.shape[0] == A.shape[1]:
                x = np.linalg.solve(A, b)
                status = "Unique solution (square system)."
            else:
                x, residuals, rnk, s = np.linalg.lstsq(A, b, rcond=None)
                status = f"Least-squares solution (square mismatch). Residual norm {np.sqrt(np.sum((A.dot(x)-b)**2)):.3e}"

        member_forces = [(m.id, float(xi)) for m, xi in zip(self.members, x)]
        self.moj_forces = member_forces
        return member_forces, status

    def create_figure(self, scale=1.0, figsize=(7, 4)):
        """
        Returns a matplotlib Figure suitable for embedding.
        Dashed black = undeformed, solid blue = deformed (if solved).
        """
        fig, ax = plt.subplots(figsize=figsize)
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')

        # --- Undeformed (dashed black) ---
        for m in self.members:
            ax.plot([m.start.x, m.end.x], [m.start.y, m.end.y],
                    'k--', alpha=0.55, linewidth=1.2, label='_nolegend_')

        # Original joint markers
        xs = [j.x for j in self.joints]
        ys = [j.y for j in self.joints]
        if xs:
            ax.scatter(xs, ys, c='black', s=40, zorder=5)
            for j in self.joints:
                ax.text(j.x, j.y, f" {j.id}", fontsize=8,
                        color='black', verticalalignment='bottom')

        # Support symbols (triangle)
        for j in self.joints:
            if j.support_x or j.support_y:
                ax.plot(j.x, j.y, marker='^', color='green',
                        markersize=10, zorder=4, label='_nolegend_')

        # Load arrows
        arrow_scale = 0.0
        if self.members:
            lengths = [m.length() for m in self.members]
            arrow_scale = max(lengths) * 0.15
        for j in self.joints:
            fx, fy = j.load_x, j.load_y
            mag = np.hypot(fx, fy)
            if mag > 0 and arrow_scale > 0:
                norm = arrow_scale / mag
                ax.annotate('', xy=(j.x + fx * norm, j.y + fy * norm),
                             xytext=(j.x, j.y),
                             arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

        # --- Deformed (solid blue) ---
        if hasattr(self, 'displacements'):
            coords = [(j.x + scale * self.displacements[i][0],
                       j.y + scale * self.displacements[i][1])
                      for i, j in enumerate(self.joints)]

            for m in self.members:
                i = self.joints.index(m.start)
                j_idx = self.joints.index(m.end)
                ax.plot([coords[i][0], coords[j_idx][0]],
                        [coords[i][1], coords[j_idx][1]],
                        'b-', linewidth=2, label='_nolegend_')

            dxs = [c[0] for c in coords]
            dys = [c[1] for c in coords]
            ax.scatter(dxs, dys, c='red', s=40, zorder=6)
            for idx, j in enumerate(self.joints):
                ax.text(coords[idx][0], coords[idx][1], f" {j.id}'",
                        fontsize=8, color='blue', verticalalignment='bottom')

            # Legend proxies
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D([0], [0], color='black', linestyle='--', label='Undeformed'),
                Line2D([0], [0], color='blue',  linestyle='-',  label=f'Deformed (×{scale:.0f})'),
            ]
            ax.legend(handles=legend_elements, fontsize=8, loc='best')

        # Auto-scale with margin
        all_x = list(xs)
        all_y = list(ys)
        if hasattr(self, 'displacements'):
            for i, j in enumerate(self.joints):
                all_x.append(j.x + scale * self.displacements[i][0])
                all_y.append(j.y + scale * self.displacements[i][1])

        if all_x and all_y:
            xspan = max(all_x) - min(all_x) or 1.0
            yspan = max(all_y) - min(all_y) or 1.0
            margin = 0.18
            ax.set_xlim(min(all_x) - margin * xspan, max(all_x) + margin * xspan)
            ax.set_ylim(min(all_y) - margin * yspan, max(all_y) + margin * yspan)

        ax.set_aspect('equal', 'box')
        ax.grid(True, linestyle=':', alpha=0.4)
        ax.set_xlabel('X (m)', fontsize=9)
        ax.set_ylabel('Y (m)', fontsize=9)
        ax.set_title('Truss — dashed: undeformed  |  solid blue: deformed', fontsize=9)
        fig.tight_layout()
        return fig


# -------------------------
# GUI
# -------------------------
class TrussGUI:
    def __init__(self, root):
        self.root = root
        root.title("Truss Solver GUI")
        self.truss = Truss()
        self.canvas_widget = None   # the FigureCanvasTkAgg instance
        self._current_fig = None    # keep a reference — do NOT close until replaced
        self._build_ui()
        # Draw empty canvas on startup so the plot area is never blank
        self.plot_truss()

    def _build_ui(self):
        frm = ttk.Frame(self.root, padding=8)
        frm.grid(row=0, column=0, sticky='nsew')
        # Let the window resize gracefully
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        frm.columnconfigure(0, weight=1)
        frm.columnconfigure(1, weight=0)
        frm.rowconfigure(4, weight=1)   # results row
        frm.rowconfigure(5, weight=3)   # plot row — gets most of the space

        # ── Joint input ──────────────────────────────────────────────────────
        joint_frame = ttk.LabelFrame(frm, text="Joints")
        joint_frame.grid(row=0, column=0, sticky='nw', padx=6, pady=6)

        ttk.Label(joint_frame, text="ID").grid(row=0, column=0)
        self.joint_id = ttk.Entry(joint_frame, width=6)
        self.joint_id.grid(row=0, column=1)
        ttk.Label(joint_frame, text="X").grid(row=0, column=2)
        self.joint_x = ttk.Entry(joint_frame, width=6)
        self.joint_x.grid(row=0, column=3)
        ttk.Label(joint_frame, text="Y").grid(row=0, column=4)
        self.joint_y = ttk.Entry(joint_frame, width=6)
        self.joint_y.grid(row=0, column=5)
        self.sup_x_var = tk.IntVar()
        self.sup_y_var = tk.IntVar()
        ttk.Checkbutton(joint_frame, text="Support X", variable=self.sup_x_var).grid(row=1, column=0, columnspan=2)
        ttk.Checkbutton(joint_frame, text="Support Y", variable=self.sup_y_var).grid(row=1, column=2, columnspan=2)
        ttk.Button(joint_frame, text="Add Joint", command=self.add_joint).grid(row=1, column=4, columnspan=2)

        self.joint_listbox = tk.Listbox(joint_frame, height=5, width=55)
        self.joint_listbox.grid(row=2, column=0, columnspan=6, pady=4)

        # ── Member input ──────────────────────────────────────────────────────
        member_frame = ttk.LabelFrame(frm, text="Members")
        member_frame.grid(row=1, column=0, sticky='nw', padx=6, pady=6)

        ttk.Label(member_frame, text="ID").grid(row=0, column=0)
        self.mem_id = ttk.Entry(member_frame, width=6)
        self.mem_id.grid(row=0, column=1)
        ttk.Label(member_frame, text="Start Joint").grid(row=0, column=2)
        self.mem_start = ttk.Combobox(member_frame, values=[], width=8)
        self.mem_start.grid(row=0, column=3)
        ttk.Label(member_frame, text="End Joint").grid(row=0, column=4)
        self.mem_end = ttk.Combobox(member_frame, values=[], width=8)
        self.mem_end.grid(row=0, column=5)
        ttk.Label(member_frame, text="A (m²)").grid(row=1, column=0)
        self.mem_A = ttk.Entry(member_frame, width=8)
        self.mem_A.insert(0, "1e-3")
        self.mem_A.grid(row=1, column=1)
        ttk.Label(member_frame, text="E (Pa)").grid(row=1, column=2)
        self.mem_E = ttk.Entry(member_frame, width=12)
        self.mem_E.insert(0, "210e9")
        self.mem_E.grid(row=1, column=3, columnspan=2)
        ttk.Button(member_frame, text="Add Member", command=self.add_member).grid(row=1, column=5)

        self.member_listbox = tk.Listbox(member_frame, height=5, width=60)
        self.member_listbox.grid(row=2, column=0, columnspan=6, pady=4)

        # ── Loads ─────────────────────────────────────────────────────────────
        load_frame = ttk.LabelFrame(frm, text="Loads")
        load_frame.grid(row=2, column=0, sticky='nw', padx=6, pady=6)
        ttk.Label(load_frame, text="Joint").grid(row=0, column=0)
        self.load_joint = ttk.Combobox(load_frame, values=[], width=8)
        self.load_joint.grid(row=0, column=1)
        ttk.Label(load_frame, text="Fx").grid(row=0, column=2)
        self.load_fx = ttk.Entry(load_frame, width=8)
        self.load_fx.insert(0, "0.0")
        self.load_fx.grid(row=0, column=3)
        ttk.Label(load_frame, text="Fy").grid(row=0, column=4)
        self.load_fy = ttk.Entry(load_frame, width=8)
        self.load_fy.insert(0, "0.0")
        self.load_fy.grid(row=0, column=5)
        ttk.Button(load_frame, text="Apply Load", command=self.apply_load).grid(row=0, column=6)

        # ── Action panel ─────────────────────────────────────────────────────
        action_frame = ttk.LabelFrame(frm, text="Actions")
        action_frame.grid(row=0, column=1, rowspan=3, sticky='ne', padx=6, pady=6)

        btns = [
            ("Solve (Stiffness)",      self.solve_stiffness),
            ("Solve (Method of Joints)", self.solve_moj),
            ("Update Plot",            self.plot_truss),
            ("Verify Equilibrium",     self.verify_equilibrium),
            ("Clear All",              self.clear_all),
        ]
        for r, (label, cmd) in enumerate(btns):
            ttk.Button(action_frame, text=label, command=cmd).grid(
                row=r, column=0, pady=4, sticky='ew')

        ttk.Label(action_frame, text="Deformation scale").grid(row=len(btns), column=0, pady=(10, 0))
        self.scale_var = tk.DoubleVar(value=1000.0)
        ttk.Scale(action_frame, from_=0.0, to=50000.0, orient='horizontal',
                  variable=self.scale_var).grid(row=len(btns)+1, column=0, sticky='ew', pady=(0, 4))
        ttk.Entry(action_frame, textvariable=self.scale_var, width=10).grid(
            row=len(btns)+2, column=0, sticky='ew')

        # ── Results text ──────────────────────────────────────────────────────
        res_frame = ttk.LabelFrame(frm, text="Results")
        res_frame.grid(row=3, column=0, columnspan=2, sticky='nsew', padx=6, pady=6)
        res_frame.columnconfigure(0, weight=1)
        self.results = tk.Text(res_frame, height=12, width=100)
        self.results.grid(row=0, column=0, sticky='nsew')
        sb = ttk.Scrollbar(res_frame, orient='vertical', command=self.results.yview)
        sb.grid(row=0, column=1, sticky='ns')
        self.results.configure(yscrollcommand=sb.set)

        # ── Truss plot panel ─────────────────────────────────────────────────
        self.plot_frame = ttk.LabelFrame(frm, text="Truss View")
        self.plot_frame.grid(row=4, column=0, columnspan=2, sticky='nsew', padx=6, pady=6)
        # CRITICAL: give weight so the frame (and canvas inside) actually expand
        self.plot_frame.columnconfigure(0, weight=1)
        self.plot_frame.rowconfigure(0, weight=1)

    # ── Combobox refresh ─────────────────────────────────────────────────────
    def refresh_comboboxes(self):
        names = [j.id for j in self.truss.joints]
        self.mem_start['values'] = names
        self.mem_end['values'] = names
        self.load_joint['values'] = names

    # ── Add joint ────────────────────────────────────────────────────────────
    def add_joint(self):
        jid = self.joint_id.get().strip()
        try:
            x = float(self.joint_x.get())
            y = float(self.joint_y.get())
        except ValueError:
            messagebox.showerror("Input error", "Invalid joint coordinates.")
            return
        if not jid:
            messagebox.showerror("Input error", "Joint ID required.")
            return
        j = Joint(jid, x, y,
                  support_x=bool(self.sup_x_var.get()),
                  support_y=bool(self.sup_y_var.get()))
        self.truss.add_joint(j)
        self.joint_listbox.insert(tk.END,
            f"{j.id}: ({j.x}, {j.y})  SX={j.support_x}  SY={j.support_y}")
        self.refresh_comboboxes()
        for w in (self.joint_id, self.joint_x, self.joint_y):
            w.delete(0, tk.END)
        self.sup_x_var.set(0)
        self.sup_y_var.set(0)
        self.plot_truss()   # redraw immediately so user sees the joint

    # ── Add member ────────────────────────────────────────────────────────────
    def add_member(self):
        mid = self.mem_id.get().strip()
        start_name = self.mem_start.get().strip()
        end_name   = self.mem_end.get().strip()
        if not mid or not start_name or not end_name:
            messagebox.showerror("Input error", "Member ID and start/end joints required.")
            return
        if start_name == end_name:
            messagebox.showerror("Input error", "Start and end joints must be different.")
            return
        start = next((j for j in self.truss.joints if j.id == start_name), None)
        end   = next((j for j in self.truss.joints if j.id == end_name),   None)
        if start is None or end is None:
            messagebox.showerror("Input error", "Selected joints not found.")
            return
        try:
            A = float(self.mem_A.get())
            E = float(self.mem_E.get())
        except ValueError:
            messagebox.showerror("Input error", "Invalid A or E.")
            return
        m = Member(mid, start, end, E=E, A=A)
        self.truss.add_member(m)
        self.member_listbox.insert(tk.END,
            f"{m.id}: {start.id}–{end.id}  L={m.length():.3f}m  A={m.A}  E={m.E:.2e}")
        self.mem_id.delete(0, tk.END)
        self.plot_truss()   # redraw immediately so user sees the member

    # ── Apply load ────────────────────────────────────────────────────────────
    def apply_load(self):
        joint_name = self.load_joint.get().strip()
        if not joint_name:
            messagebox.showerror("Input error", "Select a joint for the load.")
            return
        joint = next((j for j in self.truss.joints if j.id == joint_name), None)
        if joint is None:
            messagebox.showerror("Input error", "Joint not found.")
            return
        try:
            fx = float(self.load_fx.get())
            fy = float(self.load_fy.get())
        except ValueError:
            messagebox.showerror("Input error", "Invalid load values.")
            return
        joint.set_load(fx, fy)
        self.joint_listbox.delete(0, tk.END)
        for j in self.truss.joints:
            self.joint_listbox.insert(tk.END,
                f"{j.id}: ({j.x}, {j.y})  SX={j.support_x}  SY={j.support_y}"
                f"  Load=({j.load_x}, {j.load_y})")
        self.load_fx.delete(0, tk.END); self.load_fx.insert(0, "0.0")
        self.load_fy.delete(0, tk.END); self.load_fy.insert(0, "0.0")
        self.plot_truss()

    # ── Solve (stiffness) ─────────────────────────────────────────────────────
    def solve_stiffness(self):
        try:
            disps, forces = self.truss.solve_stiffness()
        except Exception as e:
            messagebox.showerror("Solve error", str(e))
            return

        self.results.delete('1.0', tk.END)
        self.results.insert(tk.END, "=" * 55 + "\n")
        self.results.insert(tk.END, "STIFFNESS METHOD RESULTS\n")
        self.results.insert(tk.END, "=" * 55 + "\n\n")
        self.results.insert(tk.END, "Nodal displacements (ux, uy) [m]:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        for idx, joint in enumerate(self.truss.joints):
            ux, uy = disps[idx]
            self.results.insert(tk.END, f"  Joint {joint.id}: ux={ux:.6e}  uy={uy:.6e}\n")

        self.results.insert(tk.END, "\nMember axial forces (+ tension, – compression) [N]:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        for mid, N in forces:
            self.results.insert(tk.END,
                f"  Member {mid}: {N:.4f} N  [{'T' if N >= 0 else 'C'}]\n")

        self.results.insert(tk.END, "\nSupport Reactions [N]:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        reactions = self.truss.reactions
        if not reactions:
            self.results.insert(tk.END, "  (No supports defined)\n")
        else:
            reac_by_joint = {}
            for (jid, axis), val in reactions.items():
                reac_by_joint.setdefault(jid, {})[axis] = val
            for jid, comps in reac_by_joint.items():
                parts = [f"Rx={comps['x']:.4f} N" if 'x' in comps else "",
                         f"Ry={comps['y']:.4f} N" if 'y' in comps else ""]
                self.results.insert(tk.END,
                    f"  Joint {jid}: {',  '.join(p for p in parts if p)}\n")

        self._append_equilibrium_check()

        self.joint_listbox.delete(0, tk.END)
        for j in self.truss.joints:
            rx = f"{j.reaction_x:.2f}" if j.reaction_x is not None else "?"
            ry = f"{j.reaction_y:.2f}" if j.reaction_y is not None else "?"
            self.joint_listbox.insert(tk.END,
                f"{j.id}: ({j.x}, {j.y})  SX={j.support_x}  SY={j.support_y}"
                f"  Load=({j.load_x},{j.load_y})  Reac=({rx},{ry})")

        self.plot_truss()

    def _append_equilibrium_check(self):
        reactions = getattr(self.truss, 'reactions', {})
        total_fx = sum(j.load_x for j in self.truss.joints)
        total_fy = sum(j.load_y for j in self.truss.joints)
        total_rx = sum(v for (jid, ax), v in reactions.items() if ax == 'x')
        total_ry = sum(v for (jid, ax), v in reactions.items() if ax == 'y')
        net_x = total_fx + total_rx
        net_y = total_fy + total_ry
        tol = 1e-6
        ok_x = abs(net_x) < tol * max(1.0, abs(total_rx))
        ok_y = abs(net_y) < tol * max(1.0, abs(total_ry))
        self.results.insert(tk.END, "\nGlobal Equilibrium Check:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        self.results.insert(tk.END,
            f"  Sum Fx: {net_x:.4e} N  {'✓ OK' if ok_x else '✗ CHECK'}\n")
        self.results.insert(tk.END,
            f"  Sum Fy: {net_y:.4e} N  {'✓ OK' if ok_y else '✗ CHECK'}\n")

    # ── Solve (method of joints) ───────────────────────────────────────────────
    def solve_moj(self):
        try:
            forces, status = self.truss.solve_method_of_joints()
        except Exception as e:
            messagebox.showerror("MOJ error", str(e))
            return
        self.results.delete('1.0', tk.END)
        self.results.insert(tk.END, "=" * 55 + "\n")
        self.results.insert(tk.END, "METHOD OF JOINTS RESULTS\n")
        self.results.insert(tk.END, "=" * 55 + "\n\n")
        self.results.insert(tk.END, f"Status: {status}\n\n")
        self.results.insert(tk.END, "Member axial forces (+ tension, – compression) [N]:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        for mid, N in forces:
            self.results.insert(tk.END,
                f"  Member {mid}: {N:.4f} N  [{'T' if N >= 0 else 'C'}]\n")
        self.results.insert(tk.END, "\nAuto-computed Support Reactions used [N]:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        for j in self.truss.joints:
            if j.support_x or j.support_y:
                rx = f"{j.reaction_x:.4f}" if j.reaction_x is not None else "N/A"
                ry = f"{j.reaction_y:.4f}" if j.reaction_y is not None else "N/A"
                self.results.insert(tk.END,
                    f"  Joint {j.id}: Rx={rx} N,  Ry={ry} N\n")

    # ── Verify equilibrium ────────────────────────────────────────────────────
    def verify_equilibrium(self):
        if not hasattr(self.truss, 'reactions'):
            messagebox.showinfo("Info", "Run 'Solve (Stiffness)' first to compute reactions.")
            return
        self.results.delete('1.0', tk.END)
        self.results.insert(tk.END, "GLOBAL EQUILIBRIUM VERIFICATION\n")
        self.results.insert(tk.END, "=" * 55 + "\n\n")
        reactions = self.truss.reactions
        self.results.insert(tk.END, "Applied loads per joint [N]:\n")
        for j in self.truss.joints:
            if j.load_x != 0.0 or j.load_y != 0.0:
                self.results.insert(tk.END,
                    f"  Joint {j.id}: Fx={j.load_x:.4f}  Fy={j.load_y:.4f}\n")
        self.results.insert(tk.END, "\nComputed support reactions [N]:\n")
        reac_by_joint = {}
        for (jid, ax), val in reactions.items():
            reac_by_joint.setdefault(jid, {})[ax] = val
        for jid, comps in reac_by_joint.items():
            parts = [f"Rx={comps['x']:.4f}" if 'x' in comps else "",
                     f"Ry={comps['y']:.4f}" if 'y' in comps else ""]
            self.results.insert(tk.END,
                f"  Joint {jid}: {',  '.join(p for p in parts if p)}\n")
        self._append_equilibrium_check()

    # ── PLOT (KEY FIX) ────────────────────────────────────────────────────────
    def plot_truss(self):
        """
        Embed a matplotlib Figure inside plot_frame.

        Key fixes vs original:
          • Do NOT call plt.close(fig) while the canvas is still alive —
            that destroys the Figure and blanks/crashes the widget.
          • Keep a reference to the old Figure and close it ONLY after the
            new canvas has been created and packed.
          • Call self.root.update() after packing so Tkinter performs a
            geometry pass and the canvas actually becomes visible.
        """
        try:
            scale = float(self.scale_var.get())
        except Exception:
            scale = 1000.0
            self.scale_var.set(scale)

        try:
            new_fig = self.truss.create_figure(scale=scale, figsize=(8, 4))

            # Destroy the old canvas widget first
            if self.canvas_widget is not None:
                try:
                    self.canvas_widget.get_tk_widget().destroy()
                except Exception:
                    pass
                self.canvas_widget = None

            # Close old figure AFTER the old canvas widget is gone
            if self._current_fig is not None:
                try:
                    plt.close(self._current_fig)
                except Exception:
                    pass
                self._current_fig = None

            # Embed the new figure
            self._current_fig = new_fig
            self.canvas_widget = FigureCanvasTkAgg(new_fig, master=self.plot_frame)
            tk_canvas = self.canvas_widget.get_tk_widget()
            # grid instead of pack so it respects the frame's weight settings
            tk_canvas.grid(row=0, column=0, sticky='nsew')
            self.canvas_widget.draw()

            # Force Tkinter to perform a layout pass — makes the canvas visible immediately
            self.root.update()

        except Exception as e:
            messagebox.showerror("Plot error", str(e))

    # ── Clear all ─────────────────────────────────────────────────────────────
    def clear_all(self):
        self.truss = Truss()
        self.joint_listbox.delete(0, tk.END)
        self.member_listbox.delete(0, tk.END)
        self.results.delete('1.0', tk.END)
        if self.canvas_widget is not None:
            try:
                self.canvas_widget.get_tk_widget().destroy()
            except Exception:
                pass
            self.canvas_widget = None
        if self._current_fig is not None:
            try:
                plt.close(self._current_fig)
            except Exception:
                pass
            self._current_fig = None
        self.refresh_comboboxes()
        self.plot_truss()   # draw empty axes


# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = TrussGUI(root)
    root.geometry("1200x900")
    root.minsize(900, 700)
    root.mainloop()