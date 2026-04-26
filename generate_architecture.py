import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ── Setup Figure ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')
plt.rcParams['font.family'] = 'serif'

# ── Helper Functions ───────────────────────────────────────────
def draw_box(ax, x, y, width, height, text, facecolor, edgecolor, fontsize=12, fontweight='bold', text_color='#111111'):
    box = patches.FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=1,rounding_size=2",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=2.5, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + width/2, y + height/2, text,
        ha='center', va='center', fontsize=fontsize,
        fontweight=fontweight, color=text_color, zorder=4,
        linespacing=1.4
    )
    return x + width/2, y + height/2

def draw_arrow(ax, x1, y1, x2, y2, text='', rad=0.0, offset_text=(0,0), align='center'):
    # Draw arrow
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->,head_width=0.6,head_length=0.8", color='#455A64', lw=2.5, connectionstyle=f"arc3,rad={rad}"),
        zorder=2
    )
    # Add text box
    if text:
        tx = (x1 + x2)/2 + offset_text[0]
        ty = (y1 + y2)/2 + offset_text[1]
        ax.text(
            tx, ty, text,
            ha=align, va='center', fontsize=11, fontweight='bold', color='#263238',
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#B0BEC5", lw=1, alpha=0.95),
            zorder=5
        )

def draw_path_arrow(ax, points, text, text_pos, align='center'):
    """Draws an arrow along multiple points (e.g., L-shaped)"""
    import matplotlib.path as mpath
    Path = mpath.Path
    path = Path(points, [Path.MOVETO] + [Path.LINETO]*(len(points)-1))
    patch = patches.PathPatch(path, facecolor='none', edgecolor='#455A64', lw=2.5, zorder=2)
    ax.add_patch(patch)
    
    # Add arrow head at the end
    ax.annotate(
        "", xy=points[-1], xytext=points[-2],
        arrowprops=dict(arrowstyle="->,head_width=0.6,head_length=0.8", color='#455A64', lw=2.5),
        zorder=2
    )
    
    if text:
        ax.text(
            text_pos[0], text_pos[1], text,
            ha=align, va='center', fontsize=11, fontweight='bold', color='#263238',
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec="#B0BEC5", lw=1, alpha=0.95),
            zorder=5, rotation=90 if points[0][0] == points[-1][0] else 0
        )

# ── Draw Components (Boxes) ────────────────────────────────────

# 1. Edge Clients (Bottom)
c_clients = draw_box(ax, 25, 5, 50, 14, 
    "Edge Devices (Federated Clients $1 \\dots N$)\n"
    "$\\bullet$ Local Training on private data\n"
    "$\\bullet$ Compute Model Updates $\\Delta w_i^t$", 
    facecolor='#F3E5F5', edgecolor='#8E24AA', fontsize=12)

# 2. TES (Middle)
c_tes = draw_box(ax, 25, 32, 50, 18, 
    "Trust Evaluation System (TES)\n"
    "$\\bullet$ Contribution Scoring (Loss differential)\n"
    "$\\bullet$ Directional Alignment Check (Cosine Similarity)\n"
    "$\\bullet$ Anomaly Detection (Statistical Variance)\n"
    "$\\Rightarrow$ Outputs Trust Score $T_i^t$", 
    facecolor='#FFF3E0', edgecolor='#F57C00', fontsize=12)

# 3. Reputation Manager (Middle-Left)
c_rep = draw_box(ax, 25, 62, 22, 12, 
    "Reputation Manager\n"
    "EMA Weighting Function\n"
    "$\\Rightarrow$ Outputs $R_i^t$", 
    facecolor='#E8F5E9', edgecolor='#43A047', fontsize=11)

# 4. Aggregator (Top)
c_agg = draw_box(ax, 25, 86, 50, 12, 
    "Global Aggregation Server\n"
    "$w_{global}^{t+1} = w_{global}^t + \\sum_{i=1}^N R_i^t \\cdot \\Delta w_i^t$", 
    facecolor='#E3F2FD', edgecolor='#1E88E5', fontsize=13)

# 5. Blockchain Ledger (Right)
c_block = draw_box(ax, 80, 32, 15, 42, 
    "Blockchain\nLedger\n\n"
    "$\\bullet$ Immutable\n"
    "$\\bullet$ Transparent\n"
    "$\\bullet$ Auditable\n\n"
    "Stores:\n$T_i^t$ & $R_i^t$", 
    facecolor='#FFFDE7', edgecolor='#FBC02D', fontsize=11)


# ── Draw Data Flow (Arrows) ────────────────────────────────────

# Clients -> TES
draw_arrow(ax, 50, 19, 50, 32, "1. Submit Local Updates ($\\Delta w_i^t$)", offset_text=(0, 0))

# TES -> RepManager
draw_arrow(ax, 36, 50, 36, 62, "2. Trust Scores ($T_i^t$)", offset_text=(0, 0))

# RepManager -> Aggregator
draw_arrow(ax, 36, 74, 36, 86, "3. Rep Weights ($R_i^t$)", offset_text=(0, 0))

# TES -> Aggregator (Forwarding updates)
draw_arrow(ax, 64, 50, 64, 86, "4. Validated Updates ($\\Delta w_i^t$)", offset_text=(0, 0))

# TES -> Blockchain
draw_arrow(ax, 75, 41, 80, 41, "Log $T_i^t$", offset_text=(0, 0))

# RepManager -> Blockchain
draw_arrow(ax, 47, 68, 80, 68, "Log $R_i^t$", offset_text=(0, 0))

# Aggregator -> Clients (Global Broadcast via left side)
draw_path_arrow(ax, 
    points=[(25, 92), (10, 92), (10, 12), (25, 12)], 
    text="5. Broadcast Global Model ($w_{global}^{t+1}$)", 
    text_pos=(7, 52), align='center'
)

# ── Title ──────────────────────────────────────────────────────
plt.title("System Architecture and Data Flow of the TES Framework", 
          fontsize=18, fontweight='bold', pad=20, fontfamily='serif', color='#212121')

plt.tight_layout()
plt.savefig('report_figures/fig8_system_architecture.png', dpi=300, bbox_inches='tight')
print("Architecture figure generated successfully at report_figures/fig8_system_architecture.png")
