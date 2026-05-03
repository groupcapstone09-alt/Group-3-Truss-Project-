# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 15:57:34 2026

@author: admin
"""

# -*- coding: utf-8 -*-
"""
Truss Solver GUI with embedded truss view (before + after deformation).
Added: embedded matplotlib canvas inside Tkinter, deformation scale slider,
and Truss.create_figure to produce a Figure for embedding.
Save as a .py file and run with Python 3 (requires numpy, matplotlib, tkinter).
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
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
        # reactions are always auto-computed by the solvers
        self.reaction_x = None
        self.reaction_y = None

    def set_load(self, fx=0.0, fy=0.0):
        self.load_x = float(fx)
        self.load_y = float(fy)

class Member:
    def __init__(self, id, start: Joint, end: Joint, E=210e9, A=1e-4):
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

    def add_joint(self, joint: Joint):
        self.joints.append(joint)

    def add_member(self, member: Member):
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

        # member axial forces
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

        # Compute support reactions
        self.reactions = self.compute_reactions(K, u, F)

        # Write computed reactions back to joints so MOJ can use them automatically
        for idx, joint in enumerate(self.joints):
            rx_val = self.reactions.get((joint.id, 'x'), None)
            ry_val = self.reactions.get((joint.id, 'y'), None)
            if joint.support_x and rx_val is not None:
                joint.reaction_x = rx_val
            if joint.support_y and ry_val is not None:
                joint.reaction_y = ry_val

        return self.displacements, self.member_forces

    def compute_reactions(self, K, u, F):
        """
        Compute support reactions as R = K*u - F.
        Non-zero only at constrained (supported) DOFs.
        Returns a dict: {(joint_id, 'x'): value, (joint_id, 'y'): value, ...}
        """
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

        # ---- AUTO-COMPUTE REACTIONS INTERNALLY ----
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

        # Write auto-computed reactions to joints
        for idx, joint in enumerate(self.joints):
            rx_val = auto_reactions.get((joint.id, 'x'), None)
            ry_val = auto_reactions.get((joint.id, 'y'), None)
            if joint.support_x and rx_val is not None:
                joint.reaction_x = rx_val
            if joint.support_y and ry_val is not None:
                joint.reaction_y = ry_val
        # -------------------------------------------

        # unknowns: member axial forces (order = self.members)
        A = np.zeros((2 * j_count, m_count))
        b = np.zeros(2 * j_count)

        # Build equilibrium equations for each joint
        for ji, joint in enumerate(self.joints):
            row_fx = 2 * ji
            row_fy = 2 * ji + 1
            # contributions from connected members
            for mi, m in enumerate(self.members):
                c, s = m.direction_cosines()
                if m.start is joint:
                    A[row_fx, mi] += c
                    A[row_fy, mi] += s
                elif m.end is joint:
                    A[row_fx, mi] -= c
                    A[row_fy, mi] -= s
            # RHS: negative of external loads and known reactions at this joint
            b[row_fx] = -joint.load_x
            b[row_fy] = -joint.load_y
            if joint.reaction_x is not None:
                b[row_fx] -= joint.reaction_x
            if joint.reaction_y is not None:
                b[row_fy] -= joint.reaction_y

        # Solve the system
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

    def plot(self, scale=1.0, show_labels=True):
        fig, ax = plt.subplots()
        # original (dashed)
        for m in self.members:
            x = [m.start.x, m.end.x]
            y = [m.start.y, m.end.y]
            ax.plot(x, y, 'k--', linewidth=1, alpha=0.6)
        # deformed (if available)
        if hasattr(self, 'displacements'):
            deformed_coords = []
            for idx, joint in enumerate(self.joints):
                dx, dy = self.displacements[idx]
                deformed_coords.append((joint.x + scale * dx, joint.y + scale * dy))
            for m in self.members:
                i = self.joints.index(m.start)
                j = self.joints.index(m.end)
                x = [deformed_coords[i][0], deformed_coords[j][0]]
                y = [deformed_coords[i][1], deformed_coords[j][1]]
                ax.plot(x, y, 'b-', linewidth=2)
            # plot deformed joints
            dxs = [self.joints[i].x + scale * self.displacements[i][0] for i in range(len(self.joints))]
            dys = [self.joints[i].y + scale * self.displacements[i][1] for i in range(len(self.joints))]
            ax.scatter(dxs, dys, c='r', label='Deformed joints')
        # plot original joints
        xs = [j.x for j in self.joints]
        ys = [j.y for j in self.joints]
        ax.scatter(xs, ys, c='k', label='Original joints')
        if show_labels:
            for idx, joint in enumerate(self.joints):
                ax.text(joint.x, joint.y, f"{joint.id}", color='black')
                if hasattr(self, 'displacements'):
                    ax.text(joint.x + scale * self.displacements[idx][0],
                            joint.y + scale * self.displacements[idx][1],
                            f"{joint.id}'", color='red')
        ax.set_aspect('equal', 'box')
        ax.set_title('Truss: dashed original, blue deformed (scaled)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.grid(True)
        ax.legend()
        plt.show()

    # New: create_figure returns a matplotlib Figure for embedding in Tkinter
    def create_figure(self, scale=1.0, figsize=(6,4)):
        fig, ax = plt.subplots(figsize=figsize)
        # Undeformed truss
        for m in self.members:
            if m.start.x is None or m.end.x is None:
                continue
            ax.plot([m.start.x, m.end.x], [m.start.y, m.end.y], 'k--', alpha=0.6, linewidth=1)

        # Deformed truss (if available)
        if hasattr(self, 'displacements'):
            coords = []
            for i, j in enumerate(self.joints):
                if j.x is None:
                    coords.append((None, None))
                else:
                    dx, dy = self.displacements[i]
                    coords.append((j.x + scale * dx, j.y + scale * dy))
            for m in self.members:
                i = self.joints.index(m.start)
                j = self.joints.index(m.end)
                if coords[i][0] is None or coords[j][0] is None:
                    continue
                ax.plot([coords[i][0], coords[j][0]], [coords[i][1], coords[j][1]], 'b-', linewidth=2)

        # Joint markers and labels
        xs = [j.x for j in self.joints if j.x is not None]
        ys = [j.y for j in self.joints if j.y is not None]
        if xs and ys:
            ax.scatter(xs, ys, c='k', zorder=5)
            for j in self.joints:
                if j.x is not None:
                    ax.text(j.x, j.y, j.id, fontsize=9, verticalalignment='bottom', horizontalalignment='right')

        ax.set_aspect('equal', 'box')
        ax.grid(True)
        # Auto-scale view with margin
        all_x = [x for x in xs]
        all_y = [y for y in ys]
        if hasattr(self, 'displacements'):
            for i, j in enumerate(self.joints):
                if j.x is not None:
                    dx, dy = self.displacements[i]
                    all_x.append(j.x + scale * dx)
                    all_y.append(j.y + scale * dy)
        if all_x and all_y:
            xmin, xmax = min(all_x), max(all_x)
            ymin, ymax = min(all_y), max(all_y)
            dx = xmax - xmin if xmax > xmin else 1.0
            dy = ymax - ymin if ymax > ymin else 1.0
            margin = 0.1
            ax.set_xlim(xmin - margin*dx, xmax + margin*dx)
            ax.set_ylim(ymin - margin*dy, ymax + margin*dy)

        return fig

# -------------------------
# GUI
# -------------------------
class TrussGUI:
    def __init__(self, root):
        self.root = root
        root.title("Truss Solver GUI (embedded view)")
        self.truss = Truss()
        self.canvas = None
        self._build_ui()

    def _build_ui(self):
        frm = ttk.Frame(self.root, padding=8)
        frm.grid(row=0, column=0, sticky='nsew')
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # --- Joint input ---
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

        # Joint list
        self.joint_listbox = tk.Listbox(joint_frame, height=6, width=55)
        self.joint_listbox.grid(row=2, column=0, columnspan=6, pady=6)

        # --- Member input ---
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
        ttk.Label(member_frame, text="A (m^2)").grid(row=1, column=0)
        self.mem_A = ttk.Entry(member_frame, width=8)
        self.mem_A.insert(0, "1e-3")
        self.mem_A.grid(row=1, column=1)
        ttk.Label(member_frame, text="E (Pa)").grid(row=1, column=2)
        self.mem_E = ttk.Entry(member_frame, width=12)
        self.mem_E.insert(0, "210e9")
        self.mem_E.grid(row=1, column=3, columnspan=2)
        ttk.Button(member_frame, text="Add Member", command=self.add_member).grid(row=1, column=5)

        self.member_listbox = tk.Listbox(member_frame, height=6, width=60)
        self.member_listbox.grid(row=2, column=0, columnspan=6, pady=6)

        # --- Loads ---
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

        # --- Actions and results ---
        action_frame = ttk.LabelFrame(frm, text="Actions")
        action_frame.grid(row=0, column=1, rowspan=3, sticky='ne', padx=6, pady=6)

        ttk.Button(action_frame, text="Solve (Stiffness)", command=self.solve_stiffness).grid(row=0, column=0, pady=4, sticky='ew')
        ttk.Button(action_frame, text="Solve (Method of Joints)", command=self.solve_moj).grid(row=1, column=0, pady=4, sticky='ew')
        ttk.Button(action_frame, text="Plot (embedded)", command=self.plot_truss).grid(row=2, column=0, pady=4, sticky='ew')
        ttk.Button(action_frame, text="Clear All", command=self.clear_all).grid(row=3, column=0, pady=4, sticky='ew')
        ttk.Button(action_frame, text="Verify Equilibrium", command=self.verify_equilibrium).grid(row=4, column=0, pady=4, sticky='ew')

        # Deformation scale slider
        ttk.Label(action_frame, text="Deformation scale").grid(row=5, column=0, pady=(8,0))
        self.scale_var = tk.DoubleVar(value=1000.0)
        self.scale_slider = ttk.Scale(action_frame, from_=0.0, to=10000.0, orient='horizontal', variable=self.scale_var)
        self.scale_slider.grid(row=6, column=0, sticky='ew', pady=(0,8))
        self.scale_entry = ttk.Entry(action_frame, textvariable=self.scale_var, width=8)
        self.scale_entry.grid(row=7, column=0, sticky='ew')

        # Results text
        res_frame = ttk.LabelFrame(frm, text="Results")
        res_frame.grid(row=3, column=0, columnspan=2, sticky='nsew', padx=6, pady=6)
        self.results = tk.Text(res_frame, height=14, width=100)
        self.results.grid(row=0, column=0)

        # Plot frame (embedded)
        plot_frame = ttk.LabelFrame(frm, text="Truss View")
        plot_frame.grid(row=4, column=0, columnspan=2, sticky='nsew', padx=6, pady=6)
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)
        self.plot_frame = plot_frame

    # --- GUI helper methods ---
    def refresh_comboboxes(self):
        names = [j.id for j in self.truss.joints]
        self.mem_start['values'] = names
        self.mem_end['values'] = names
        self.load_joint['values'] = names

    def add_joint(self):
        jid = self.joint_id.get().strip()
        try:
            x = float(self.joint_x.get())
            y = float(self.joint_y.get())
        except ValueError:
            messagebox.showerror("Input error", "Invalid joint coordinates.")
            return
        if jid == "":
            messagebox.showerror("Input error", "Joint ID required.")
            return
        j = Joint(jid, x, y, support_x=bool(self.sup_x_var.get()), support_y=bool(self.sup_y_var.get()))
        self.truss.add_joint(j)
        self.joint_listbox.insert(tk.END, f"{j.id}: ({j.x}, {j.y}) SX={j.support_x} SY={j.support_y}")
        self.refresh_comboboxes()
        self.joint_id.delete(0, tk.END)
        self.joint_x.delete(0, tk.END)
        self.joint_y.delete(0, tk.END)
        self.sup_x_var.set(0)
        self.sup_y_var.set(0)

    def add_member(self):
        mid = self.mem_id.get().strip()
        start_name = self.mem_start.get().strip()
        end_name = self.mem_end.get().strip()
        if mid == "" or start_name == "" or end_name == "":
            messagebox.showerror("Input error", "Member ID and start/end joints required.")
            return
        if start_name == end_name:
            messagebox.showerror("Input error", "Start and end joints must be different.")
            return
        start = next((j for j in self.truss.joints if j.id == start_name), None)
        end = next((j for j in self.truss.joints if j.id == end_name), None)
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
        self.member_listbox.insert(tk.END, f"{m.id}: {start.id} - {end.id}  L={m.length():.3f} A={m.A} E={m.E}")
        self.mem_id.delete(0, tk.END)

    def apply_load(self):
        joint_name = self.load_joint.get().strip()
        if joint_name == "":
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
        # update joint list display
        self.joint_listbox.delete(0, tk.END)
        for j in self.truss.joints:
            self.joint_listbox.insert(tk.END, f"{j.id}: ({j.x}, {j.y}) SX={j.support_x} SY={j.support_y} Load=({j.load_x},{j.load_y})")
        self.load_fx.delete(0, tk.END)
        self.load_fy.delete(0, tk.END)
        self.load_fx.insert(0, "0.0")
        self.load_fy.insert(0, "0.0")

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

        self.results.insert(tk.END, "\nMember axial forces (+ tension, - compression) [N]:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        for mid, N in forces:
            state = "T" if N >= 0 else "C"
            self.results.insert(tk.END, f"  Member {mid}: {N:.4f} N  [{state}]\n")

        self.results.insert(tk.END, "\nSupport Reactions (automatically computed) [N]:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        reactions = self.truss.reactions
        if not reactions:
            self.results.insert(tk.END, "  (No supports defined)\n")
        else:
            reac_by_joint = {}
            for (jid, axis), val in reactions.items():
                if jid not in reac_by_joint:
                    reac_by_joint[jid] = {}
                reac_by_joint[jid][axis] = val
            for jid, comps in reac_by_joint.items():
                parts = []
                if 'x' in comps:
                    parts.append(f"Rx={comps['x']:.4f} N")
                if 'y' in comps:
                    parts.append(f"Ry={comps['y']:.4f} N")
                self.results.insert(tk.END, f"  Joint {jid}: {',  '.join(parts)}\n")

        self._append_equilibrium_check()

        # Update joint listbox to show computed reactions
        self.joint_listbox.delete(0, tk.END)
        for j in self.truss.joints:
            rx_disp = f"{j.reaction_x:.2f}" if j.reaction_x is not None else "?"
            ry_disp = f"{j.reaction_y:.2f}" if j.reaction_y is not None else "?"
            self.joint_listbox.insert(
                tk.END,
                f"{j.id}: ({j.x}, {j.y}) SX={j.support_x} SY={j.support_y} "
                f"Load=({j.load_x},{j.load_y}) Reac=({rx_disp},{ry_disp})"
            )

        # Update embedded plot automatically after solve
        self.plot_truss()

    def _append_equilibrium_check(self):
        """
        Appends a global equilibrium check to the results box.
        Sum of all applied loads + computed reactions should be ~0 in each direction.
        """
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
        self.results.insert(tk.END, f"  Sum Fx (loads + reactions): {net_x:.4e} N  {'✓ OK' if ok_x else '✗ CHECK'}\n")
        self.results.insert(tk.END, f"  Sum Fy (loads + reactions): {net_y:.4e} N  {'✓ OK' if ok_y else '✗ CHECK'}\n")

    def solve_moj(self):
        """
        Method of Joints solve.
        Reactions are auto-computed internally — no manual overrides.
        """
        try:
            forces, status = self.truss.solve_method_of_joints()
        except Exception as e:
            messagebox.showerror("MOJ error", str(e))
            return
        self.results.delete('1.0', tk.END)
        self.results.insert(tk.END, "=" * 55 + "\n")
        self.results.insert(tk.END, "METHOD OF JOINTS RESULTS\n")
        self.results.insert(tk.END, "=" * 55 + "\n\n")
        self.results.insert(tk.END, "  [Reactions auto-computed internally — no manual input needed]\n\n")
        self.results.insert(tk.END, f"Status: {status}\n\n")
        self.results.insert(tk.END, "Member axial forces (+ tension, - compression) [N]:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        for mid, N in forces:
            state = "T" if N >= 0 else "C"
            self.results.insert(tk.END, f"  Member {mid}: {N:.4f} N  [{state}]\n")

        # Also display the auto-computed reactions for reference
        self.results.insert(tk.END, "\nAuto-computed Support Reactions used [N]:\n")
        self.results.insert(tk.END, "-" * 40 + "\n")
        for j in self.truss.joints:
            if j.support_x or j.support_y:
                rx_disp = f"{j.reaction_x:.4f}" if j.reaction_x is not None else "N/A"
                ry_disp = f"{j.reaction_y:.4f}" if j.reaction_y is not None else "N/A"
                self.results.insert(tk.END, f"  Joint {j.id}: Rx={rx_disp} N,  Ry={ry_disp} N\n")

    def verify_equilibrium(self):
        """Standalone equilibrium check button — requires stiffness solve first."""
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
                self.results.insert(tk.END, f"  Joint {j.id}: Fx={j.load_x:.4f}  Fy={j.load_y:.4f}\n")
        self.results.insert(tk.END, "\nComputed support reactions [N]:\n")
        reac_by_joint = {}
        for (jid, ax), val in reactions.items():
            reac_by_joint.setdefault(jid, {})[ax] = val
        for jid, comps in reac_by_joint.items():
            parts = []
            if 'x' in comps:
                parts.append(f"Rx={comps['x']:.4f}")
            if 'y' in comps:
                parts.append(f"Ry={comps['y']:.4f}")
            self.results.insert(tk.END, f"  Joint {jid}: {',  '.join(parts)}\n")
        self._append_equilibrium_check()

    def plot_truss(self):
        """
        Create a Figure from the Truss and embed it into the Tkinter plot_frame.
        Shows undeformed (dashed black) and deformed (solid blue) shapes together.
        """
        try:
            scale = float(self.scale_var.get())
        except Exception:
            scale = 1000.0
            self.scale_var.set(scale)

        try:
            fig = self.truss.create_figure(scale=scale, figsize=(6,4))
            # Embed in Tkinter
            if self.canvas:
                try:
                    self.canvas.get_tk_widget().destroy()
                except Exception:
                    pass
                self.canvas = None
                plt.close('all')
            self.canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
            widget = self.canvas.get_tk_widget()
            widget.pack(fill=tk.BOTH, expand=True)
            self.canvas.draw()
            plt.close(fig)
        except Exception as e:
            messagebox.showerror("Plot error", str(e))

    def clear_all(self):
        self.truss = Truss()
        self.joint_listbox.delete(0, tk.END)
        self.member_listbox.delete(0, tk.END)
        self.results.delete('1.0', tk.END)
        if self.canvas:
            try:
                self.canvas.get_tk_widget().destroy()
            except Exception:
                pass
            self.canvas = None
        self.refresh_comboboxes()

# -------------------------
# Run GUI
# -------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = TrussGUI(root)
    root.geometry("1100x800")
    root.mainloop()
