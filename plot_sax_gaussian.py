import argparse
import string

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm


def sax_breakpoints(alphabet_size):
    return norm.ppf(np.linspace(0.0, 1.0, alphabet_size + 1)[1:-1])


def index_to_label(index):
    letters = string.ascii_lowercase
    base = len(letters)
    label = ""
    n = index
    while True:
        label = letters[n % base] + label
        n = n // base - 1
        if n < 0:
            break
    return label


def main():
    parser = argparse.ArgumentParser(
        description="Plot Gaussian PDF with SAX breakpoints and symbols"
    )
    parser.add_argument("--alphabet-size", type=int, default=10)
    parser.add_argument("--tail-prob", type=float, default=0.001)
    parser.add_argument("--xmin", type=float, default=None)
    parser.add_argument("--xmax", type=float, default=None)
    parser.add_argument("--save", type=str, default=None)
    parser.add_argument("--no-show", action="store_true")

    args = parser.parse_args()

    if args.alphabet_size < 2:
        raise ValueError("alphabet-size must be >= 2")

    bps = sax_breakpoints(args.alphabet_size)

    if args.xmin is None or args.xmax is None:
        xmin = norm.ppf(args.tail_prob)
        xmax = norm.ppf(1.0 - args.tail_prob)
    else:
        xmin = args.xmin
        xmax = args.xmax

    if xmin >= xmax:
        raise ValueError("xmin must be < xmax")

    x = np.linspace(xmin, xmax, 1000)
    y = norm.pdf(x)
    y_max = np.max(y)

    plt.figure(figsize=(10, 4))
    plt.plot(x, y, color="black", lw=2, label="Gaussian PDF")

    for bp in bps:
        if xmin <= bp <= xmax:
            plt.axvline(bp, color="gray", linestyle="--", lw=1)

    edges = np.concatenate([[xmin], bps, [xmax]])
    for i in range(args.alphabet_size):
        left = edges[i]
        right = edges[i + 1]
        mid = 0.5 * (left + right)
        label = index_to_label(i)
        y_label = norm.pdf(mid) + 0.03 * y_max
        plt.text(mid, y_label, label, ha="center", va="bottom", fontsize=12)

    plt.title(f"Gaussian SAX breakpoints (alphabet={args.alphabet_size})")
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.ylim(0, y_max * 1.25)

    if args.save:
        plt.savefig(args.save, dpi=150, bbox_inches="tight")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
