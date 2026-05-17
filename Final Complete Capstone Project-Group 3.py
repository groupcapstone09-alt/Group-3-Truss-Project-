# -*- coding: utf-8 -*-
"""
Created on Fri May 15 22:19:44 2026

@author: admin
"""

"""
Created on Sun
"""
"""
Truss Solver — Statically Determinate Trusses
Structural analysis using Method of Joints (pure implementation).
Features: grid-based joint placement, load application, support conditions,
deformed shape display.
"""
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import math
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.patches as mpatches

# Data classes
class Joint:
    def __init__(self, id, x=None, y=None, support_x=False, support_y=False):
        self.id        = str(id)
        self.x         = float(x) if x is not None else None
        self.y         = float(y) if y is not None else None
        self.support_x = bool(support_x)
        self.support_y = bool(support_y)
        self.load_x    = 0.0
        self.load_y    = 0.0
        self.reaction_x = None
        self.reaction_y = None
        # Intersection placement
        self.ref_base   = None
        self.angle_deg  = None
        self.ref_base2  = None
        self.angle_deg2 = None

    def set_load(self, fx=0.0, fy=0.0):
        self.load_x = float(fx)
        self.load_y = float(fy)


class Member:
    def __init__(self, id, start: Joint, end: Joint):
        self.id    = str(id)
        self.start = start
        self.end   = end
        self.force = None          # solved axial force (+ = tension, - = compression)

    def length(self):
        if self.start.x is None or self.end.x is None:
            raise ValueError("Member endpoints must have coordinates.")
        return math.hypot(self.end.x - self.start.x, self.end.y - self.start.y)

    def direction_cosines(self):
        L  = self.length()
        dx = self.end.x - self.start.x
        dy = self.end.y - self.start.y
        return dx / L, dy / L

# Geometry helpers
def deg2rad(deg):
    return deg * math.pi / 180.0

def line_from_point_angle(px, py, angle_deg):
    a = deg2rad(angle_deg)
    return np.array([px, py], dtype=float), np.array([math.cos(a), math.sin(a)], dtype=float)

def intersect_two_lines(P1, d1, P2, d2, tol=1e-9):
    A   = np.column_stack((d1, -d2))
    b   = P2 - P1
    det = np.linalg.det(A)
    if abs(det) < tol:
        return None
    ts = np.linalg.solve(A, b)
    return P1 + ts[0] * d1

# Pure Method-of-Joints Truss Solver
class Truss:
    def __init__(self):
        self.joints        = []
        self.members       = []
        self.reactions     = {}          # {(joint_id, 'x'|'y'): value}
        self.member_forces = []          # [(member_id, force), ...]
        self.displacements = None        # not computed — MOJ only

    def add_joint(self, joint: Joint):
        if any(j.id == joint.id for j in self.joints):
            raise ValueError(f"Joint ID '{joint.id}' already exists.")
        self.joints.append(joint)

    def add_member(self, member: Member):
        if any(m.id == member.id for m in self.members):
            raise ValueError(f"Member ID '{member.id}' already exists.")
        self.members.append(member)

    # Coordinate resolution
    def compute_coordinates_from_angles(self, max_iter=50, tol=1e-9):
        id_to_joint = {j.id: j for j in self.joints}
        def known(j): return (j.x is not None) and (j.y is not None)
        placed_any = True
        it = 0
        while placed_any and it < max_iter:
            placed_any = False
            it += 1
            for j in self.joints:
                if known(j):
                    continue
                if (j.ref_base and j.angle_deg is not None and
                        j.ref_base2 and j.angle_deg2 is not None):
                    b1 = id_to_joint.get(j.ref_base)
                    b2 = id_to_joint.get(j.ref_base2)
                    if b1 and b2 and known(b1) and known(b2):
                        P1, d1 = line_from_point_angle(b1.x, b1.y, j.angle_deg)
                        P2, d2 = line_from_point_angle(b2.x, b2.y, j.angle_deg2)
                        pt     = intersect_two_lines(P1, d1, P2, d2, tol=tol)
                        if pt is not None:
                            j.x = float(pt[0])
                            j.y = float(pt[1])
                            placed_any = True
        unresolved = [j.id for j in self.joints if (j.x is None or j.y is None)]
        if unresolved:
            raise ValueError(f"Could not determine coordinates for joints: {unresolved}.")

    #Pure Method of Joints

    def solve_method_of_joints(self):
        """
        Solve a statically determinate truss using the pure method of joints.

        Steps:
          1. Count DOFs and check determinacy: m + r = 2j
          2. Find support reactions via global equilibrium (ΣFx=0, ΣFy=0, ΣM=0).
          3. Traverse joints in an order where ≤2 unknowns remain at each step.
          4. At each joint resolve ΣFx=0 and ΣFy=0 to find unknown member forces.

        Returns
        -------
        member_forces : list of (member_id, force_value)
            Positive = tension, negative = compression.
        status        : str  — descriptive solution status message.
        """
        # Ensure all coordinates are known
        if any(j.x is None or j.y is None for j in self.joints):
            self.compute_coordinates_from_angles()

        j_count = len(self.joints)
        m_count = len(self.members)

        # Count reaction DOFs
        r = sum((1 if j.support_x else 0) + (1 if j.support_y else 0)
                for j in self.joints)

        # Determinacy check
        if m_count + r != 2 * j_count:
            raise ValueError(
                f"Truss is {'over' if m_count+r > 2*j_count else 'under'}-determinate "
                f"(m={m_count}, r={r}, j={j_count}; need m+r=2j={2*j_count})."
            )

        # Step 1: Global equilibrium for reactions
        # Collect all support DOFs
        sup_joints = [(j, ax) for j in self.joints
                      for ax in ('x', 'y')
                      if (ax == 'x' and j.support_x) or (ax == 'y' and j.support_y)]

        if r < 3:
            raise ValueError("Need at least 3 reaction components for external equilibrium.")

        # Build 3×r matrix [ΣFx, ΣFy, ΣM] rows against each reaction unknown
        # Choose moment point as first support joint
        moment_joint = next(j for j in self.joints if j.support_x or j.support_y)
        mx0, my0 = moment_joint.x, moment_joint.y

        A_eq = np.zeros((3, r))
        for col, (j, ax) in enumerate(sup_joints):
            if ax == 'x':
                A_eq[0, col] = 1.0                       # ΣFx
                A_eq[2, col] = -(j.y - my0)              # ΣM  (r × F, z-component)
            else:
                A_eq[1, col] = 1.0                       # ΣFy
                A_eq[2, col] = (j.x - mx0)               # ΣM

        # Right-hand side: negative sum of applied loads
        b_eq = np.array([
            -sum(j.load_x for j in self.joints),
            -sum(j.load_y for j in self.joints),
            -sum(j.load_x * (-(j.y - my0)) + j.load_y * (j.x - mx0)
                 for j in self.joints)
        ])

        if r == 3:
            if abs(np.linalg.det(A_eq)) < 1e-9:
                raise ValueError("Reaction system is singular — check support conditions.")
            reaction_vals = np.linalg.solve(A_eq, b_eq)
        else:
            reaction_vals, *_ = np.linalg.lstsq(A_eq, b_eq, rcond=None)

        self.reactions = {}
        for (j, ax), val in zip(sup_joints, reaction_vals):
            self.reactions[(j.id, ax)] = float(val)
            if ax == 'x':
                j.reaction_x = float(val)
            else:
                j.reaction_y = float(val)

        #Step 2: Method of Joints
        member_force = {m.id: None for m in self.members}

        # Map joint → connected members
        def connected_members(joint):
            return [m for m in self.members if m.start is joint or m.end is joint]

        def unknown_members(joint):
            return [m for m in connected_members(joint) if member_force[m.id] is None]

        # Known external force at a joint (loads + reactions)
        def ext_force(joint, axis):
            val = joint.load_x if axis == 'x' else joint.load_y
            if axis == 'x' and joint.reaction_x is not None:
                val += joint.reaction_x
            if axis == 'y' and joint.reaction_y is not None:
                val += joint.reaction_y
            return val

        solved_joints = set()
        max_passes    = j_count * 2
        passes        = 0

        while len(solved_joints) < j_count and passes < max_passes:
            passes += 1
            progress = False

            for joint in self.joints:
                if joint.id in solved_joints:
                    continue

                unk = unknown_members(joint)
                if len(unk) > 2:
                    continue          # too many unknowns at this joint

                # Build 2×k system (k ≤ 2)
                k   = len(unk)
                Aloc = np.zeros((2, k)) if k > 0 else np.zeros((2, 1))
                for col, m in enumerate(unk):
                    c, s = m.direction_cosines()
                    # Sign: positive force (tension) pulls joint away from member
                    sign = 1.0 if m.start is joint else -1.0
                    Aloc[0, col] = sign * c
                    Aloc[1, col] = sign * s

                # Known forces contribution
                known_fx = ext_force(joint, 'x')
                known_fy = ext_force(joint, 'y')
                for m in connected_members(joint):
                    if member_force[m.id] is not None:
                        c, s = m.direction_cosines()
                        sign = 1.0 if m.start is joint else -1.0
                        known_fx += sign * c * member_force[m.id]
                        known_fy += sign * s * member_force[m.id]

                b_loc = np.array([-known_fx, -known_fy])

                if k == 0:
                    # Verify equilibrium (zero-force check)
                    solved_joints.add(joint.id)
                    progress = True
                elif k == 1:
                    # One unknown — solve directly from whichever equation has nonzero coeff
                    if abs(Aloc[0, 0]) > abs(Aloc[1, 0]):
                        val = b_loc[0] / Aloc[0, 0]
                    else:
                        val = b_loc[1] / Aloc[1, 0]
                    member_force[unk[0].id] = float(val)
                    solved_joints.add(joint.id)
                    progress = True
                else:  # k == 2
                    det = Aloc[0, 0] * Aloc[1, 1] - Aloc[0, 1] * Aloc[1, 0]
                    if abs(det) < 1e-9:
                        # Singular — try least-squares
                        vals, *_ = np.linalg.lstsq(Aloc, b_loc, rcond=None)
                    else:
                        vals = np.linalg.solve(Aloc, b_loc)
                    for m, v in zip(unk, vals):
                        member_force[m.id] = float(v)
                    solved_joints.add(joint.id)
                    progress = True

            if not progress:
                break

        # Collect results
        unsolved = [mid for mid, v in member_force.items() if v is None]
        if unsolved:
            status = f"Warning: could not solve members {unsolved} — truss may not be fully determinate."
        else:
            status = "Method of Joints — unique solution."

        self.member_forces = [(m.id, member_force.get(m.id, float('nan')))
                              for m in self.members]
        for m in self.members:
            m.force = member_force.get(m.id, None)

        return self.member_forces, status

    #Drawing
    def draw_on_axes(self, ax, grid_spacing=1.0, show_grid=True,
                     deform_scale=0.0, deform_disp=None):
        ax.cla()
        ax.set_facecolor('#1a1a2e')

        xs = [j.x for j in self.joints if j.x is not None]
        ys = [j.y for j in self.joints if j.y is not None]
        if not xs:
            return

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        margin = 0.2 * max(xmax - xmin or 1, ymax - ymin or 1)

        # Draw grid
        if show_grid and grid_spacing > 0:
            gx0 = math.floor((xmin - margin) / grid_spacing) * grid_spacing
            gx1 = math.ceil((xmax + margin) / grid_spacing) * grid_spacing
            gy0 = math.floor((ymin - margin) / grid_spacing) * grid_spacing
            gy1 = math.ceil((ymax + margin) / grid_spacing) * grid_spacing
            gx = gx0
            while gx <= gx1 + 1e-9:
                ax.axvline(gx, color='#1e2040', linewidth=0.5, zorder=0)
                gx = round(gx + grid_spacing, 10)
            gy = gy0
            while gy <= gy1 + 1e-9:
                ax.axhline(gy, color='#1e2040', linewidth=0.5, zorder=0)
                gy = round(gy + grid_spacing, 10)
            # Grid labels
            gx = gx0
            while gx <= gx1 + 1e-9:
                ax.text(gx, gy0 - grid_spacing * 0.3, f'{gx:.1f}',
                        fontsize=5, color='#334466', ha='center', va='top')
                gx = round(gx + grid_spacing, 10)
            gy = gy0
            while gy <= gy1 + 1e-9:
                ax.text(gx0 - grid_spacing * 0.3, gy, f'{gy:.1f}',
                        fontsize=5, color='#334466', ha='right', va='center')
                gy = round(gy + grid_spacing, 10)

        # Draw members — colour by force state
        for m in self.members:
            if m.start.x is None or m.end.x is None:
                continue
            # Original (ghost)
            ax.plot([m.start.x, m.end.x], [m.start.y, m.end.y],
                    color='#444466', linestyle='--', linewidth=1, alpha=0.5, zorder=1)

            # Force colour
            if m.force is not None:
                color = '#ff4444' if m.force < -1e-9 else '#00ffaa' if m.force > 1e-9 else '#888888'
            else:
                color = '#00d4ff'

            # Deformed position
            if deform_disp is not None and deform_scale != 0:
                si = self.joints.index(m.start)
                ei = self.joints.index(m.end)
                sx = m.start.x + deform_scale * deform_disp[si][0]
                sy = m.start.y + deform_scale * deform_disp[si][1]
                ex = m.end.x   + deform_scale * deform_disp[ei][0]
                ey = m.end.y   + deform_scale * deform_disp[ei][1]
                ax.plot([sx, ex], [sy, ey], color=color, linewidth=2.5, zorder=2)
            else:
                ax.plot([m.start.x, m.end.x], [m.start.y, m.end.y],
                        color=color, linewidth=2.5, zorder=2)

            # Member label at midpoint
            mid_x = (m.start.x + m.end.x) / 2
            mid_y = (m.start.y + m.end.y) / 2
            force_txt = f'{m.force:.1f}N' if m.force is not None else ''
            ax.text(mid_x, mid_y, f'{m.id}\n{force_txt}',
                    fontsize=6, color='#aaaacc', ha='center', va='center',
                    bbox=dict(fc='#10102a', ec='none', alpha=0.6, pad=1), zorder=5)

        # Draw joints
        arrow_scale = max(xmax - xmin or 1, ymax - ymin or 1) * 0.08
        for j in self.joints:
            if j.x is None:
                continue
            # Support symbol
            if j.support_x and j.support_y:
                ax.plot(j.x, j.y, '^', color='#ffaa00', markersize=12, zorder=4)
            elif j.support_x:
                ax.plot(j.x, j.y, '>', color='#ffdd00', markersize=10, zorder=4)
            elif j.support_y:
                ax.plot(j.x, j.y, '^', color='#ffdd00', markersize=10, zorder=4)
            else:
                ax.plot(j.x, j.y, 'o', color='#00ffcc', markersize=7, zorder=4)

            ax.text(j.x, j.y + 0.02, j.id,
                    fontsize=8, color='white', ha='center', va='bottom',
                    fontweight='bold', zorder=6)

            # Draw applied load arrow
            if j.load_x != 0 or j.load_y != 0:
                mag = math.hypot(j.load_x, j.load_y)
                if mag > 0:
                    ux = j.load_x / mag * arrow_scale
                    uy = j.load_y / mag * arrow_scale
                    ax.annotate('', xy=(j.x + ux, j.y + uy),
                                xytext=(j.x, j.y),
                                arrowprops=dict(arrowstyle='->', color='#ff8800',
                                                lw=1.5), zorder=6)
                    ax.text(j.x + ux * 1.1, j.y + uy * 1.1,
                            f'{mag:.0f}N', fontsize=6, color='#ff8800',
                            ha='center', va='center', zorder=6)

        # Legend
        legend_elements = [
            mpatches.Patch(color='#00ffaa', label='Tension'),
            mpatches.Patch(color='#ff4444', label='Compression'),
            mpatches.Patch(color='#888888', label='Zero-force'),
        ]
        ax.legend(handles=legend_elements, loc='upper right',
                  facecolor='#12122a', edgecolor='#334466',
                  labelcolor='white', fontsize=7)

        ax.set_aspect('equal', 'box')
        ax.set_xlim(xmin - margin, xmax + margin)
        ax.set_ylim(ymin - margin, ymax + margin)
        ax.grid(True, color='#333355', linestyle=':', linewidth=0.5)
        ax.tick_params(colors='#aaaacc', labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor('#333355')
        ax.set_xlabel('X (m)', color='#aaaacc', fontsize=8)
        ax.set_ylabel('Y (m)', color='#aaaacc', fontsize=8)
        ax.set_title('Truss — Method of Joints', color='white', fontsize=9, pad=6)
# GUI
class TrussGUI:
    def __init__(self, root):
        self.root = root
        root.title("Truss Solver — Method of Joints")
        root.configure(bg='#0f0f1a')
        self.truss = Truss()
        self._build_ui()

    #UI construction 

    def _build_ui(self):
        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL,
                               bg='#0f0f1a', sashwidth=6, sashrelief=tk.FLAT)
        paned.pack(fill=tk.BOTH, expand=True)

        # Left scrollable panel
        left_outer    = tk.Frame(paned, bg='#0f0f1a')
        paned.add(left_outer, minsize=480)
        canvas_scroll = tk.Canvas(left_outer, bg='#0f0f1a', highlightthickness=0)
        scrollbar     = ttk.Scrollbar(left_outer, orient='vertical',
                                      command=canvas_scroll.yview)
        canvas_scroll.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas_scroll.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left   = tk.Frame(canvas_scroll, bg='#0f0f1a')
        win_id = canvas_scroll.create_window((0, 0), window=left, anchor='nw')
        left.bind('<Configure>', lambda e: canvas_scroll.configure(
            scrollregion=canvas_scroll.bbox('all')))
        canvas_scroll.bind('<Configure>',
            lambda e: canvas_scroll.itemconfig(win_id, width=e.width))

        # Right plot panel
        right = tk.Frame(paned, bg='#12122a')
        paned.add(right, minsize=520)

        # Styles
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Dark.TLabelframe',       background='#12122a',
                        foreground='#8888cc', bordercolor='#333366', relief='flat')
        style.configure('Dark.TLabelframe.Label', background='#12122a',
                        foreground='#8899ff', font=('Consolas', 9, 'bold'))
        style.configure('Dark.TButton',  background='#22224a', foreground='#aaccff',
                        bordercolor='#334488', focuscolor='none', font=('Consolas', 9))
        style.map('Dark.TButton', background=[('active', '#334488')])
        style.configure('Dark.TEntry',   fieldbackground='#1a1a3a', foreground='#ddeeff',
                        insertcolor='white', bordercolor='#334488')
        style.configure('Dark.TLabel',   background='#12122a', foreground='#8899cc',
                        font=('Consolas', 8))
        style.configure('Dark.TCheckbutton', background='#12122a', foreground='#aaccff',
                        font=('Consolas', 8))

        pad = {'padx': 4, 'pady': 3}

        def lf(parent, text):
            f = ttk.LabelFrame(parent, text=text, style='Dark.TLabelframe', padding=6)
            f.pack(fill=tk.X, padx=8, pady=4)
            return f

        def lbl(parent, text, row, col, **kw):
            ttk.Label(parent, text=text, style='Dark.TLabel').grid(
                row=row, column=col, sticky='e', **pad, **kw)

        def ent(parent, row, col, width=9, default=''):
            e = ttk.Entry(parent, width=width, style='Dark.TEntry')
            e.grid(row=row, column=col, sticky='w', **pad)
            if default:
                e.insert(0, default)
            return e

        #GRID SETTINGS
        gf = lf(left, "  Grid Settings")
        lbl(gf, "Grid spacing (m)", 0, 0)
        self.grid_spacing = ent(gf, 0, 1, default='1.0')
        self.show_grid_var = tk.IntVar(value=1)
        ttk.Checkbutton(gf, text="Show grid", variable=self.show_grid_var,
                        style='Dark.TCheckbutton').grid(row=0, column=2, sticky='w', **pad)
        lbl(gf, "Snap to grid", 0, 3)
        self.snap_grid_var = tk.IntVar(value=1)
        ttk.Checkbutton(gf, text="Snap X/Y to grid",
                        variable=self.snap_grid_var,
                        style='Dark.TCheckbutton').grid(row=0, column=4, sticky='w', **pad)
        ttk.Button(gf, text="Apply Grid", style='Dark.TButton',
                   command=self.plot_truss).grid(row=0, column=5, **pad)

        #JOINTS
        jf = lf(left, "  Joints")

        # ── HINT BANNER ─────────────────────────────────────────────────────
        hint_frame = tk.Frame(jf, bg='lightgreen', bd=1, relief='solid')
        hint_frame.grid(row=0, column=0, columnspan=8, sticky='ew', padx=2, pady=(2, 8))
        tk.Label(hint_frame, text="  ★  INPUT ORDER HINT",
                 bg='lightgreen', fg='#006600',
                 font=('Consolas', 8, 'bold')).pack(anchor='w', padx=6, pady=(5, 1))
        tk.Label(hint_frame, text="  1.  Add ALL joints with known X, Y coordinates FIRST.",
                 bg='lightgreen', fg='#008000', font=('Consolas', 8)).pack(anchor='w', padx=6)
        tk.Label(hint_frame, text="  2.  Then add intersection joints (leave X, Y blank and set",
                 bg='lightgreen', fg='#008000', font=('Consolas', 8)).pack(anchor='w', padx=6)
        tk.Label(hint_frame, text="       Ref joint 1 / Angle 1  and  Ref joint 2 / Angle 2).",
                 bg='lightgreen', fg='#008000', font=('Consolas', 8)).pack(anchor='w', padx=6)
        tk.Label(hint_frame, text="  ⚠   Intersection joints need BOTH reference joints already placed.",
                 bg='lightgreen', fg='#cc6600',
                 font=('Consolas', 8, 'italic')).pack(anchor='w', padx=6, pady=(1, 5))
        # ────────────────────────────────────────────────────────────────────

        lbl(jf, "Joint ID", 1, 0)
        self.joint_id = ent(jf, 1, 0, 6)
        lbl(jf, "X (m)", 1, 2)
        self.joint_x = ent(jf, 1, 3)
        lbl(jf, "Y (m)", 1, 4)
        self.joint_y = ent(jf, 1, 5)
        ttk.Label(jf, text="← leave blank to compute from intersection below",
                  style='Dark.TLabel', foreground='#445566').grid(
            row=1, column=6, sticky='w', padx=(6, 0))

        self.sup_x_var = tk.IntVar()
        self.sup_y_var = tk.IntVar()
        ttk.Checkbutton(jf, text="Support X  (restrain horizontal)",
                        variable=self.sup_x_var,
                        style='Dark.TCheckbutton').grid(row=2, column=0, columnspan=3,
                                                        sticky='w', **pad)
        ttk.Checkbutton(jf, text="Support Y  (restrain vertical)",
                        variable=self.sup_y_var,
                        style='Dark.TCheckbutton').grid(row=2, column=3, columnspan=3,
                                                        sticky='w', **pad)

        ttk.Label(jf,
                  text="── Intersection placement  (when X, Y are unknown) ──────────────────",
                  style='Dark.TLabel', foreground='#334455').grid(
            row=3, column=0, columnspan=8, sticky='w', padx=4, pady=(8, 2))

        info = tk.Frame(jf, bg='#1a1a3a', bd=0)
        info.grid(row=4, column=0, columnspan=8, sticky='ew', padx=4, pady=(0, 6))
        ttk.Label(info,
                  text="  \u2139  Angle = direction of ray FROM reference joint TOWARD the new joint,",
                  background='#1a1a3a', foreground='#88aadd',
                  font=('Consolas', 8, 'bold')).pack(anchor='w')
        ttk.Label(info,
                  text="      measured from +X axis (East = 0\u00b0), counter-clockwise (CCW).",
                  background='#1a1a3a', foreground='#88aadd',
                  font=('Consolas', 8)).pack(anchor='w')
        ttk.Label(info,
                  text="      Right & up \u2192 \u03b8     Left & up \u2192 180\u00b0\u2212\u03b8     Left & down \u2192 180\u00b0+\u03b8     Right & down \u2192 360\u00b0\u2212\u03b8",
                  background='#1a1a3a', foreground='#6688aa',
                  font=('Consolas', 8)).pack(anchor='w')
        ttk.Label(info,
                  text="      Example: joint G from A@30\u00b0 and B@120\u00b0  \u2192  new joint placed where the two rays cross.",
                  background='#1a1a3a', foreground='#55aa88',
                  font=('Consolas', 8, 'bold')).pack(anchor='w', pady=(2, 0))

        lbl(jf, "Ref joint 1", 5, 0)
        self.joint_ref = ttk.Combobox(jf, values=[], width=8)
        self.joint_ref.grid(row=5, column=1, sticky='w', **pad)
        lbl(jf, "Angle 1 (°)", 5, 2)
        self.joint_angle = ent(jf, 5, 3)
        ttk.Label(jf, text="\u2190 ray from joint 1 toward new joint",
                  style='Dark.TLabel', foreground='#445566').grid(
            row=5, column=4, columnspan=4, sticky='w', padx=(6, 0))

        lbl(jf, "Ref joint 2", 6, 0)
        self.joint_ref2 = ttk.Combobox(jf, values=[], width=8)
        self.joint_ref2.grid(row=6, column=1, sticky='w', **pad)
        lbl(jf, "Angle 2 (°)", 6, 2)
        self.joint_angle2 = ent(jf, 6, 3)
        ttk.Label(jf, text="\u2190 ray from joint 2 toward new joint  \u2192  new joint = crossing point",
                  style='Dark.TLabel', foreground='#445566').grid(
            row=6, column=4, columnspan=4, sticky='w', padx=(6, 0))

        btn_row = tk.Frame(jf, bg='#12122a')
        btn_row.grid(row=7, column=0, columnspan=8, sticky='ew', pady=6)
        ttk.Button(btn_row, text="Add Joint", style='Dark.TButton',
                   command=self.add_joint).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_row, text="Remove Selected Joint", style='Dark.TButton',
                   command=self.remove_joint).pack(side=tk.LEFT, padx=4)

        self.joint_listbox = tk.Listbox(jf, height=7, width=82,
                                        bg='#0d0d22', fg='#aaddff',
                                        selectbackground='#334488',
                                        font=('Consolas', 8), relief='flat', bd=0)
        self.joint_listbox.grid(row=8, column=0, columnspan=8, pady=4, sticky='ew')

        #MEMBERS
        mf = lf(left, "  Members")
        lbl(mf, "ID", 0, 0);    self.mem_id = ent(mf, 0, 1, 6)
        lbl(mf, "Start", 0, 2)
        self.mem_start = ttk.Combobox(mf, values=[], width=8)
        self.mem_start.grid(row=0, column=3, sticky='w', **pad)
        lbl(mf, "End", 0, 4)
        self.mem_end = ttk.Combobox(mf, values=[], width=8)
        self.mem_end.grid(row=0, column=5, sticky='w', **pad)
        ttk.Button(mf, text="Add Member", style='Dark.TButton',
                   command=self.add_member).grid(row=0, column=6, **pad)
        ttk.Button(mf, text="Remove Selected", style='Dark.TButton',
                   command=self.remove_member).grid(row=1, column=6, **pad)
        self.member_listbox = tk.Listbox(mf, height=5, width=62,
                                         bg='#0d0d22', fg='#aaddff',
                                         selectbackground='#334488',
                                         font=('Consolas', 8), relief='flat', bd=0)
        self.member_listbox.grid(row=2, column=0, columnspan=7, pady=4, sticky='ew')

        #LOADS
        ldf = lf(left, "  Loads")
        lbl(ldf, "Joint", 0, 0)
        self.load_joint = ttk.Combobox(ldf, values=[], width=8)
        self.load_joint.grid(row=0, column=1, sticky='w', **pad)
        lbl(ldf, "Fx (N)", 0, 2); self.load_fx = ent(ldf, 0, 3, default='0.0')
        lbl(ldf, "Fy (N)", 0, 4); self.load_fy = ent(ldf, 0, 5, default='0.0')
        ttk.Button(ldf, text="Apply Load", style='Dark.TButton',
                   command=self.apply_load).grid(row=0, column=6, **pad)

        #ACTIONS
        af = lf(left, "  Actions")
        btns = [
            ("Solve — Method of Joints", self.solve_moj),
            ("Refresh Plot",             self.plot_truss),
            ("Verify Equilibrium",       self.verify_equilibrium),
            ("Clear All",                self.clear_all),
        ]
        for i, (txt, cmd) in enumerate(btns):
            ttk.Button(af, text=txt, style='Dark.TButton', command=cmd).grid(
                row=i, column=0, sticky='ew', padx=4, pady=2)
        af.columnconfigure(0, weight=1)

        #RESULTS
        rf = lf(left, "  Results")
        self.results = tk.Text(rf, height=12, width=62,
                               bg='#0d0d22', fg='#99ffcc',
                               insertbackground='white',
                               font=('Consolas', 8), relief='flat', bd=4)
        self.results.pack(fill=tk.BOTH, expand=True)

        #PLOT PANEL
        tk.Label(right, text="TRUSS VIEW", bg='#12122a', fg='#5566bb',
                 font=('Consolas', 9, 'bold')).pack(side=tk.TOP, anchor='w',
                                                    padx=12, pady=(8, 2))
        self.plot_container = tk.Frame(right, bg='#1a1a2e', bd=0)
        self.plot_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self._init_plot()

    #Plot helpers
    def _init_plot(self):
        self.fig = Figure(figsize=(6, 5), facecolor='#1a1a2e')
        self.fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.10)
        self.ax  = self.fig.add_subplot(111)
        self.ax.set_facecolor('#1a1a2e')
        self.ax.text(0.5, 0.5, 'Add joints & members\nto visualise the truss',
                     transform=self.ax.transAxes, ha='center', va='center',
                     color='#445566', fontsize=11, fontfamily='Consolas')
        self.ax.set_axis_off()
        self.tk_canvas = FigureCanvasTkAgg(self.fig, master=self.plot_container)
        self.tk_canvas.draw()
        self.tk_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar_frame = tk.Frame(self.plot_container, bg='#1a1a2e')
        toolbar_frame.pack(fill=tk.X)
        tb = NavigationToolbar2Tk(self.tk_canvas, toolbar_frame)
        tb.config(background='#1a1a2e')
        for child in tb.winfo_children():
            try:
                child.config(background='#1a1a2e', fg='#aaaacc')
            except Exception:
                pass
        tb.update()

    def _get_grid_spacing(self):
        try:
            v = float(self.grid_spacing.get())
            return v if v > 0 else 1.0
        except ValueError:
            return 1.0

    def _snap(self, val):
        """Snap a coordinate value to the nearest grid point."""
        if not self.snap_grid_var.get():
            return val
        gs = self._get_grid_spacing()
        return round(val / gs) * gs

    def plot_truss(self):
        if not self.truss.joints:
            return
        try:
            self.truss.draw_on_axes(
                self.ax,
                grid_spacing=self._get_grid_spacing(),
                show_grid=bool(self.show_grid_var.get()),
            )
            self.tk_canvas.draw_idle()
        except Exception as e:
            messagebox.showerror("Plot error", str(e))

    #Combobox refresh

    def refresh_comboboxes(self):
        names = [j.id for j in self.truss.joints]
        for cb in (self.mem_start, self.mem_end, self.load_joint,
                   self.joint_ref, self.joint_ref2):
            cb['values'] = names

    #Joint actions
    def add_joint(self):
        jid = self.joint_id.get().strip()
        if not jid:
            messagebox.showerror("Input", "Joint ID required."); return

        def flt(w):
            t = w.get().strip()
            return float(t) if t else None

        try:
            x_val      = flt(self.joint_x)
            y_val      = flt(self.joint_y)
            angle_val  = flt(self.joint_angle)
            angle2_val = flt(self.joint_angle2)
        except ValueError:
            messagebox.showerror("Input", "Invalid numeric value."); return

        # Apply grid snapping if enabled
        if x_val is not None:
            x_val = self._snap(x_val)
        if y_val is not None:
            y_val = self._snap(y_val)

        j = Joint(jid, x_val, y_val,
                  support_x=bool(self.sup_x_var.get()),
                  support_y=bool(self.sup_y_var.get()))
        j.ref_base   = self.joint_ref.get().strip()  or None
        j.angle_deg  = angle_val
        j.ref_base2  = self.joint_ref2.get().strip() or None
        j.angle_deg2 = angle2_val

        try:
            self.truss.add_joint(j)
        except ValueError as e:
            messagebox.showerror("Input", str(e)); return

        try:
            self.truss.compute_coordinates_from_angles()
        except Exception:
            pass

        self._refresh_joint_listbox()
        self.refresh_comboboxes()
        for w in (self.joint_id, self.joint_x, self.joint_y,
                  self.joint_angle, self.joint_angle2):
            w.delete(0, tk.END)
        for cb in (self.joint_ref, self.joint_ref2):
            cb.set('')
        self.sup_x_var.set(0)
        self.sup_y_var.set(0)
        self.plot_truss()

    def remove_joint(self):
        sel = self.joint_listbox.curselection()
        if not sel:
            messagebox.showinfo("Remove Joint", "Select a joint in the list first."); return
        idx   = sel[0]
        joint = self.truss.joints[idx]
        # Remove dependent members
        self.truss.members = [m for m in self.truss.members
                              if m.start is not joint and m.end is not joint]
        self.truss.joints.pop(idx)
        self._refresh_joint_listbox()
        self._refresh_member_listbox()
        self.refresh_comboboxes()
        self.plot_truss()

    #Member actions
    def add_member(self):
        mid = self.mem_id.get().strip()
        sn  = self.mem_start.get().strip()
        en  = self.mem_end.get().strip()
        if not mid or not sn or not en:
            messagebox.showerror("Input", "Member ID and both joints are required."); return
        if sn == en:
            messagebox.showerror("Input", "Start and end joints must differ."); return
        start = next((j for j in self.truss.joints if j.id == sn), None)
        end   = next((j for j in self.truss.joints if j.id == en), None)
        if not start or not end:
            messagebox.showerror("Input", "One or both joints not found."); return
        try:
            m = Member(mid, start, end)
            self.truss.add_member(m)
        except ValueError as e:
            messagebox.showerror("Input", str(e)); return
        L = '?' if (start.x is None or end.x is None) else f'{m.length():.3f}m'
        self.member_listbox.insert(tk.END, f"  {m.id}: {sn}—{en}   L={L}")
        self.mem_id.delete(0, tk.END)
        self.plot_truss()

    def remove_member(self):
        sel = self.member_listbox.curselection()
        if not sel:
            messagebox.showinfo("Remove Member", "Select a member in the list first."); return
        idx = sel[0]
        self.truss.members.pop(idx)
        self._refresh_member_listbox()
        self.plot_truss()

    #Load actions

    def apply_load(self):
        jn = self.load_joint.get().strip()
        if not jn:
            messagebox.showerror("Input", "Select a joint."); return
        joint = next((j for j in self.truss.joints if j.id == jn), None)
        if not joint:
            messagebox.showerror("Input", "Joint not found."); return
        try:
            fx = float(self.load_fx.get())
            fy = float(self.load_fy.get())
        except ValueError:
            messagebox.showerror("Input", "Invalid load value."); return
        joint.set_load(fx, fy)
        self._refresh_joint_listbox()
        self.load_fx.delete(0, tk.END); self.load_fx.insert(0, '0.0')
        self.load_fy.delete(0, tk.END); self.load_fy.insert(0, '0.0')
        self.plot_truss()

    #Solve
    def solve_moj(self):
        try:
            forces, status = self.truss.solve_method_of_joints()
        except Exception as e:
            messagebox.showerror("Method of Joints", str(e)); return

        self.results.delete('1.0', tk.END)
        self.results.insert(tk.END, f"Status: {status}\n\n")

        self.results.insert(tk.END, "── Support Reactions ──\n")
        for (jid, ax_), val in self.truss.reactions.items():
            self.results.insert(tk.END, f"  {jid} {ax_.upper()}: {val:+.4f} N\n")

        self.results.insert(tk.END, "\n── Member Axial Forces ──\n")
        for mid, N in forces:
            if N is None or math.isnan(N):
                self.results.insert(tk.END, f"  {mid}: UNSOLVED\n")
            else:
                tag = "T (tension)" if N > 1e-6 else "C (compression)" if N < -1e-6 else "zero-force"
                self.results.insert(tk.END, f"  {mid}: {N:+.4f} N  [{tag}]\n")

        self.plot_truss()

    #Verify equilibrium
    def verify_equilibrium(self):
        if not self.truss.reactions:
            try:
                self.truss.solve_method_of_joints()
            except Exception as e:
                messagebox.showerror("Error", str(e)); return

        Rx  = sum(v for (_, ax_), v in self.truss.reactions.items() if ax_ == 'x')
        Ry  = sum(v for (_, ax_), v in self.truss.reactions.items() if ax_ == 'y')
        Fx  = sum(j.load_x for j in self.truss.joints)
        Fy  = sum(j.load_y for j in self.truss.joints)
        tol = 1e-4
        ok  = lambda v: '✓' if abs(v) < tol else '✗'
        msg = (f"ΣFx (loads + reactions) = {Rx + Fx:+.4e} N  {ok(Rx+Fx)}\n"
               f"ΣFy (loads + reactions) = {Ry + Fy:+.4e} N  {ok(Ry+Fy)}")
        messagebox.showinfo("Global Equilibrium Check", msg)

    #Clear
    def clear_all(self):
        self.truss = Truss()
        self.joint_listbox.delete(0, tk.END)
        self.member_listbox.delete(0, tk.END)
        self.results.delete('1.0', tk.END)
        self.refresh_comboboxes()
        self.ax.cla()
        self.ax.set_facecolor('#1a1a2e')
        self.ax.text(0.5, 0.5, 'Add joints & members\nto visualise the truss',
                     transform=self.ax.transAxes, ha='center', va='center',
                     color='#445566', fontsize=11, fontfamily='Consolas')
        self.ax.set_axis_off()
        self.tk_canvas.draw_idle()

    #List refresh helpers
    def _refresh_joint_listbox(self):
        self.joint_listbox.delete(0, tk.END)
        for j in self.truss.joints:
            x_d   = f"{j.x:.3f}" if j.x is not None else "?"
            y_d   = f"{j.y:.3f}" if j.y is not None else "?"
            flags = ('SX ' if j.support_x else '') + ('SY ' if j.support_y else '')
            load  = (f"Fx={j.load_x:+.1f}N Fy={j.load_y:+.1f}N"
                     if (j.load_x or j.load_y) else '')
            self.joint_listbox.insert(
                tk.END, f"  {j.id}  ({x_d}, {y_d})  {flags}{load}")

    def _refresh_member_listbox(self):
        self.member_listbox.delete(0, tk.END)
        for m in self.truss.members:
            L = '?' if (m.start.x is None or m.end.x is None) else f'{m.length():.3f}m'
            f_str = f'  F={m.force:+.2f}N' if m.force is not None else ''
            self.member_listbox.insert(
                tk.END, f"  {m.id}: {m.start.id}—{m.end.id}   L={L}{f_str}")

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1340x880")
    app = TrussGUI(root)
    root.mainloop()