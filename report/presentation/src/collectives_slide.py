"""One stand-alone slide: the two Allreduce calls we use, and how Allreduce differs from Allgather, Reduce, Bcast.
    python collectives_slide.py   ->  ../SaltSGD_collectives.pptx  (and fig/m_collectives.png)"""
from deck_kit import BODY_Y, MARGIN, blank, new_deck, notes, picture, title
from style import (DECK_DIR, GREY, GREY_LIGHT, GREY_MID, INK, ORANGE, ORANGE_LIGHT, SLATE, SLATE_LIGHT, arrow, box,
                   canvas, save, text)

OUT = DECK_DIR / "SaltSGD_collectives.pptx"
CW, CH = 0.55, 0.4          # cell size of the small number tables (inches)


def grid(ax, x, y, vals, fc, hl_fc, label, label_color=INK):
    """2 x 2 number table with the top-left cell highlighted; (x, y) = top-left corner."""
    text(ax, x + CW, y + 0.22, label, size=11, weight="bold", color=label_color)
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            on = (i, j) == (0, 0)
            box(ax, x + j * CW, y - (i + 1) * CH, CW, CH, fc=hl_fc if on else fc, ec="FFFFFF", lw=1.5, r=0.0, z=2)
            text(ax, x + (j + 0.5) * CW, y - (i + 0.5) * CH, v, size=12, weight="bold" if on else "normal",
                 color="FFFFFF" if on else INK, z=3)


def flow(ax, x0, y_top, head, sub, a, b, out, labels, op, eq, colors):
    fc, hl, dark = colors
    text(ax, x0, y_top, head, size=14, weight="bold", color=dark, ha="left")
    text(ax, x0, y_top - 0.32, sub, size=11, color=GREY, ha="left")
    y = y_top - 0.95
    xs = [x0 + 0.05, x0 + 1.75, x0 + 3.95]
    grid(ax, xs[0], y, a, fc, hl, labels[0])
    text(ax, xs[0] + 2 * CW + 0.27, y - CH, "+", size=20, weight="bold", color=dark)
    grid(ax, xs[1], y, b, fc, hl, labels[1])
    arrow(ax, (xs[1] + 2 * CW + 0.12, y - CH), (xs[2] - 0.12, y - CH), color=dark, lw=2.4, ms=16)
    text(ax, (xs[1] + 2 * CW + xs[2]) / 2, y - CH + 0.22, op, size=10.5, weight="bold", color=dark)
    grid(ax, xs[2], y, out, fc, dark, labels[2], label_color=dark)
    text(ax, x0, y - 2 * CH - 0.38, eq, size=12.5, weight="bold", color=dark, ha="left")


def compare(ax, y_top):
    text(ax, 0.1, y_top, "How the four collectives differ", size=14, weight="bold", ha="left")
    text(ax, 4.1, y_top, "3 ranks start with 1, 3 and 5. What does each rank hold afterwards?",
         size=11, color=GREY, ha="left")
    ops = [("Allreduce (SUM)", ["9", "9", "9"], "everyone gets the sum", True, ORANGE_LIGHT, ORANGE),
           ("Allgather", ["1 3 5", "1 3 5", "1 3 5"], "everyone gets every value", False, GREY_LIGHT, GREY),
           ("Reduce (SUM, root 0)", ["9", "3", "5"], "only the root gets the sum", False, GREY_LIGHT, GREY),
           ("Bcast (root 0)", ["1", "1", "1"], "root's value copied to all", True, SLATE_LIGHT, SLATE)]
    y = y_top - 0.45
    card_w, gap, x0 = 2.45, 0.17, 1.65
    row_top = lambda k: y - 0.62 - k * 0.42
    text(ax, 0.8, y - 0.38, "before", size=11, weight="bold", color=GREY)
    for k, v in enumerate(["1", "3", "5"]):
        box(ax, 0.5, row_top(k) - 0.34, 0.6, 0.34, fc="FFFFFF", ec=GREY_MID, lw=1.0, r=0.05, z=2)
        text(ax, 0.8, row_top(k) - 0.17, v, size=12, z=3)
        text(ax, 0.42, row_top(k) - 0.17, f"rank {k}", size=9.5, color=GREY, ha="right")
    arrow(ax, (1.17, row_top(1) - 0.17), (x0 - 0.06, row_top(1) - 0.17), color=GREY, lw=1.6, ms=12)
    for i, (name, vals, what, used, fc, ec) in enumerate(ops):
        cx = x0 + i * (card_w + gap)
        box(ax, cx, y - 2.15, card_w, 2.15, fc="FFFFFF", ec=ec, lw=2.2 if used else 1.0, r=0.1, z=1)
        text(ax, cx + card_w / 2, y - 0.38, name, size=12, weight="bold", color=ec if used else INK)
        for k, v in enumerate(vals):
            box(ax, cx + 0.6, row_top(k) - 0.34, card_w - 1.2, 0.34, fc=fc, ec=GREY_MID, lw=0.8, r=0.05, z=2)
            text(ax, cx + card_w / 2, row_top(k) - 0.17, v, size=12, z=3)
        text(ax, cx + card_w / 2, y - 1.97, what, size=10, color=GREY)
        if used:
            text(ax, cx + 0.15, y, "used in SaltSGD", size=9, color="FFFFFF", weight="bold", ha="left",
                 va="center", z=6, bbox=dict(boxstyle="round,pad=0.25", fc="#" + ec, ec="none"))


def figure():
    fig, ax = canvas(12.1, 5.75)
    flow(ax, 0.1, 5.5, "1  Feature team: Allreduce (SUM)", "every step · 128 KB · inside one node",
         [["0.6", "0.1"], ["0.2", "-0.4"]], [["-0.3", "0.5"], ["0.1", "0.3"]], [["0.3", "0.6"], ["0.3", "-0.1"]],
         ["rank 0: x₀·W1₀", "rank 1: x₁·W1₁", "both get u"], "SUM",
         "0.6 + (−0.3) = 0.3   (a corner of the 128 × 256 table)", (ORANGE_LIGHT, "F3A462", ORANGE))
    flow(ax, 6.25, 5.5, "2  Sample team: Allreduce (SUM) ÷ R", "every τ steps · ≈ 34 MB · across nodes",
         [["0.8", "0.2"], ["-0.1", "0.4"]], [["0.4", "0.6"], ["0.3", "0.0"]], [["0.6", "0.4"], ["0.1", "0.2"]],
         ["rank 0 (node 0)", "rank 2 (node 1)", "both get the average"], "SUM ÷ 2",
         "(0.8 + 0.4) ÷ 2 = 0.6   (R = 2 copies of one W1 block)", (SLATE_LIGHT, "8EA6BF", SLATE))
    ax.plot([0.1, 12.0], [2.95, 2.95], color="#" + GREY_MID, lw=1.0)
    ax.plot([6.05, 6.05], [3.2, 5.6], color="#" + GREY_MID, lw=1.0)
    compare(ax, 2.65)
    return save(fig, "m_collectives")


def slide(prs):
    s = blank(prs, number=False)
    title(s, "MPI Collectives: What Our Two Allreduce Calls Do")
    picture(s, "m_collectives", MARGIN, BODY_Y - 0.05, w=12.1)
    notes(s, """
SAY: Our training uses two Allreduce calls. Here is what each one does, with small numbers.
SAY: Top left, the feature team. The two ranks of a node hold different halves of the first-layer weights, so each computes a partial table of 128 samples by 256 neurons. Allreduce with SUM adds the tables cell by cell and gives the result to both ranks: 0.6 plus minus 0.3 is 0.3. The sum is exactly the full first-layer output u. Every step, 128 KB, inside one node.
SAY: Top right, the sample team. Two ranks on different nodes each hold their own copy of the same W1 block, trained on different samples. Allreduce with SUM adds the copies and each rank divides by R, here 2: 0.8 plus 0.4 is 1.2, divided by 2 is 0.6. Both copies are equal again. Only every tau steps, about 34 MB, across nodes.
SAY: Bottom: the four collectives side by side, with 3 ranks holding 1, 3 and 5. Allreduce: everyone gets the sum, 9. Allgather: everyone gets all three values. Reduce: only the root gets the sum. Bcast: the root's value is copied to everyone.
SAY: We use Allreduce because every rank needs the result to keep training; Reduce would need an extra Bcast. We use Bcast once after each average, to keep the small copied upper layers identical inside a feature team.
""")


if __name__ == "__main__":
    figure()
    prs = new_deck()
    slide(prs)
    prs.save(OUT)
    print(OUT)
