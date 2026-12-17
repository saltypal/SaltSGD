"""Build everything: figures, then the deck.   python build.py [--no-figs]"""
import sys

import figs_aws
import figs_report
import figs_intro
import figs_method
import figs_results
from deck_kit import new_deck
import notes_results
from slides import SLIDES
from style import DECK_DIR

OUT = DECK_DIR / "SaltSGD_Team10.pptx"


def main():
    if "--no-figs" not in sys.argv:
        for mod in (figs_intro, figs_method, figs_aws, figs_results, figs_report):
            for f in mod.ALL:
                f()
    prs = new_deck()
    for make in SLIDES:
        make(prs)
    notes_results.apply(prs)
    prs.core_properties.title = "SaltSGD: 2D parallel SGD for wide neural networks on AWS CPU machines"
    prs.core_properties.author = "Team 10"
    prs.save(OUT)
    print(OUT, len(prs.slides), "slides")


if __name__ == "__main__":
    main()
