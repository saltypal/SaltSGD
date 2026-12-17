"""One stand-alone slide: how 8 MPI ranks map onto the 4 x 2 grid on 4 nodes.
    python grid_slide.py   ->  ../SaltSGD_grid_mapping.pptx  (and fig/m_rank_grid.png)"""
from deck_kit import BODY_Y, MARGIN, add_text, blank, new_deck, notes, picture, table, title
from style import DECK_DIR, GREY, GREY_LIGHT, INK, ORANGE, ORANGE_LIGHT, SLATE, SLATE_LIGHT, arrow, box, canvas, chip, save, text

R, C = 4, 2
OUT = DECK_DIR / "SaltSGD_grid_mapping.pptx"


def figure():
    fig, ax = canvas(7.6, 5.6)
    x0, node_w, node_h, gap = 1.55, 4.6, 0.78, 0.2
    col_x = [x0 + 0.55, x0 + node_w - 1.85]          # left edge of the chip for c = 0 and c = 1
    chip_w, chip_h = 1.35, 0.56
    top = 4.75
    centers = {}
    for r in range(R):
        y = top - r * (node_h + gap) - node_h
        box(ax, x0, y, node_w, node_h, fc=GREY_LIGHT, ec=GREY, lw=1.0, r=0.1)
        text(ax, x0 - 0.12, y + node_h / 2, f"node {r}\n= row r = {r}", size=11, ha="right", color=INK)
        for cc in range(C):
            rank = r * C + cc
            cx = col_x[cc]
            chip(ax, cx, y + (node_h - chip_h) / 2, chip_w, chip_h, f"rank {rank}\n(r={r}, c={cc})",
                 fc=ORANGE_LIGHT, ec=ORANGE, size=10.5, weight="bold")
            centers[(r, cc)] = (cx + chip_w / 2, y + node_h / 2)
        (xa, ya), (xb, _) = centers[(r, 0)], centers[(r, 1)]
        arrow(ax, (xa + chip_w / 2 + 0.03, ya), (xb - chip_w / 2 - 0.03, ya), color=ORANGE, lw=2.4, style="<|-|>", ms=13)
    # sample teams: columns across nodes
    for cc, xoff in ((0, -0.95), (1, 0.95)):
        xs = centers[(0, cc)][0] + xoff
        ys = [centers[(r, cc)][1] for r in range(R)]
        ax.plot([xs, xs], [ys[0], ys[-1]], color="#" + SLATE, lw=2.2, ls=(0, (4, 3)), zorder=1)
        for y in ys:
            ax.plot([xs, centers[(0, cc)][0] + (0.65 if xoff < 0 else -0.65) * -1], [y, y], color="#" + SLATE,
                    lw=1.6, ls=(0, (4, 3)), zorder=1)
        ranks = ", ".join(str(r * C + cc) for r in range(R))
        text(ax, xs, top + 0.25, f"sample team c = {cc}\nranks {ranks}", size=10.5, color=SLATE, weight="bold")
    # legend
    ly = 0.7
    ax.plot([0.35, 0.85], [ly, ly], color="#" + ORANGE, lw=2.6)
    text(ax, 0.95, ly, "feature team (one row = one node): Allreduce every step, shared memory, 3.7 µs, 2.9 GB/s",
         size=10, ha="left")
    ax.plot([0.35, 0.85], [ly - 0.27, ly - 0.27], color="#" + SLATE, lw=2.2, ls=(0, (4, 3)))
    text(ax, 0.95, ly - 0.27, "sample team (one column, across nodes): average every τ steps, network, 51 µs, 1.0 GB/s",
         size=10, ha="left")
    return save(fig, "m_rank_grid")


def slide(prs):
    s = blank(prs, number=False)
    title(s, "Rank-to-Grid Mapping: 4 Nodes × 2 Processes, Grid 4 × 2")
    picture(s, "m_rank_grid", MARGIN - 0.2, BODY_Y - 0.1, w=7.5)
    x = 7.75
    add_text(s, x, BODY_Y, 5.0, 0.8, [
        [("r = rank ÷ C", {"bold": True, "color": ORANGE, "size": 16}), ("  (whole part)", {"size": 14, "color": GREY})],
        [("c = rank mod C", {"bold": True, "color": SLATE, "size": 16}), ("  with C = 2", {"size": 14, "color": GREY})],
    ])
    rows = [["rank", "node", "row r", "column c"]] + [[str(k), f"node {k // C}", str(k // C), str(k % C)] for k in range(R * C)]
    table(s, x, BODY_Y + 0.95, 4.9, rows, [1.0, 1.5, 1.1, 1.3], size=13, row_h=0.36)
    add_text(s, x, BODY_Y + 4.3, 4.95, 1.6, [
        ("C = 2 = processes per node, so every grid row is exactly one node.", {"size": 14}),
        ("Rows (feature teams) talk every step inside a node; columns (sample teams) cross nodes and talk only every τ steps.",
         {"size": 14}),
    ], space_after=8)
    notes(s, """
SAY: This is how our 8 processes land on the grid, for 4 nodes with 2 processes each, grid 4 by 2.
SAY: Each process gets a rank from 0 to 7. Its grid row is the rank divided by C, whole part, and its column is the rank mod C, with C = 2.
SAY: MPI puts consecutive ranks on the same node, so ranks 0 and 1 are on node 0, ranks 2 and 3 on node 1, and so on.
SAY: Because C equals the number of processes per node, each grid row is exactly one node. The two processes in a row are a feature team: they add their partial first-layer outputs every step, through shared memory, 3.7 microseconds and 2.9 GB per second.
SAY: The columns are the sample teams. Column 0 is ranks 0, 2, 4 and 6, one on every node. They cross the network, 51 microseconds and 1 GB per second, so they only average their weights every tau steps.
SAY: In the code this is two Comm.Split calls: one by r for the feature teams, one by c for the sample teams.
""")


if __name__ == "__main__":
    figure()
    prs = new_deck()
    slide(prs)
    prs.save(OUT)
    print(OUT)
