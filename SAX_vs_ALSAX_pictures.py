import argparse
import os
from math import inf

import matplotlib.pyplot as plt
import numpy as np

from parameters_experiment import alsax_breakpoints_dataset
from parameters_experiment import breakpoints as sax_breakpoints
from parameters_experiment import load_dataset, z_normalize


def curve_breakpoints(bps, dilatation=1.0):
	bps = np.asarray(bps, dtype=float)
	diffs = np.diff(bps)
	with np.errstate(divide="ignore", invalid="ignore"):
		curve = dilatation / (len(bps) * diffs)
	return np.where(np.isfinite(curve), curve, 0.0)


def symbolic_representation(x, breakpoints):
	res = x.copy()
	for bp in breakpoints:
		res[x > bp] = bp
	return res


def symbolic_representation_closest(x, breakpoints):
	bps = np.asarray(breakpoints, dtype=float)
	distances = np.abs(x[..., np.newaxis] - bps)
	indices = np.argmin(distances, axis=-1)
	return bps[indices]


def ensure_3d(X):
	if X.ndim == 2:
		return X[:, None, :]
	if X.ndim == 3:
		return X
	raise ValueError(f"Expected X with 2 or 3 dims, got {X.ndim}")


def sliding_windows(ts, win):
	windows = np.lib.stride_tricks.sliding_window_view(ts, win, axis=-1)
	return np.moveaxis(windows, 1, 0)


def alsax_window_max(X, win, w_idx):
	window_block = X[:, :, w_idx:w_idx + win]
	mean = np.mean(window_block, axis=-1, keepdims=True)
	std = np.std(window_block, axis=-1, keepdims=True)
	safe_std = np.where(std < 1e-6, 1.0, std)
	normed = np.where(std < 1e-6, window_block, (window_block - mean) / safe_std)
	return float(np.max(normed))


def alsax_window_min(X, win, w_idx):
	window_block = X[:, :, w_idx:w_idx + win]
	mean = np.mean(window_block, axis=-1, keepdims=True)
	std = np.std(window_block, axis=-1, keepdims=True)
	safe_std = np.where(std < 1e-6, 1.0, std)
	normed = np.where(std < 1e-6, window_block, (window_block - mean) / safe_std)
	return float(np.min(normed))


def main():
	parser = argparse.ArgumentParser(
		description="Plot SAX/ALSAX breakpoint figures using parameters_experiment breakpoints"
	)
	parser.add_argument("--dataset", type=str, default="Coffee")
	parser.add_argument("--alphabet-size", type=int, default=10)
	parser.add_argument("--win-ratio", type=float, default=0.3)
	parser.add_argument("--window-size", type=int, default=None)
	parser.add_argument("--sample-index", type=int, default=0)
	parser.add_argument("--plot-step", type=int, default=5)
	parser.add_argument("--n-plots", type=int, default=None)
	parser.add_argument("--channel", type=int, default=0)
	parser.add_argument("--save-dir", type=str, default=None)
	parser.add_argument("--no-show", action="store_true")
	parser.add_argument(
		"--compare-assignments",
		action="store_true",
		help="Plot ALSAX lower vs closest assignments and only ALSAX density",
	)

	args = parser.parse_args()

	X_train, _, _, _ = load_dataset(args.dataset)
	X_train = ensure_3d(np.asarray(X_train, dtype=float))

	ts_len = X_train.shape[-1]
	win = args.window_size if args.window_size is not None else int(ts_len * args.win_ratio)
	if win < 2:
		raise ValueError(f"Window size is too small: {win}")
	if win > ts_len:
		raise ValueError(f"Window size {win} exceeds series length {ts_len}")

	if not (0 <= args.sample_index < X_train.shape[0]):
		raise ValueError(
			f"sample-index {args.sample_index} out of range for {X_train.shape[0]} samples"
		)

	if not (0 <= args.channel < X_train.shape[1]):
		raise ValueError(
			f"channel {args.channel} out of range for {X_train.shape[1]} channels"
		)

	bps_alsax_all = alsax_breakpoints_dataset(X_train, args.alphabet_size, win)
	bps_sax = sax_breakpoints(args.alphabet_size)
	bps_sax_plot = np.concatenate([[-inf], bps_sax, [inf]])

	ts = X_train[args.sample_index]
	windows = sliding_windows(ts, win)
	n_windows = windows.shape[0]

	plot_step = max(1, args.plot_step)
	if args.n_plots is None:
		n_plots = max(1, win // plot_step)
	else:
		n_plots = max(1, args.n_plots)

	window_indices = [
		i * plot_step for i in range(n_plots) if (i * plot_step) < n_windows
	]

	if args.save_dir:
		os.makedirs(args.save_dir, exist_ok=True)

	for w_idx in window_indices:
		x = windows[w_idx, args.channel]
		x_norm = z_normalize(x)

		alsax_max = alsax_window_max(X_train, win, w_idx)
		alsax_min = alsax_window_min(X_train, win, w_idx)
		last_alsax = bps_alsax_all[w_idx][-1]
		first_alsax = bps_alsax_all[w_idx][0]
		if alsax_max <= last_alsax:
			prev_alsax = bps_alsax_all[w_idx][-2] if len(bps_alsax_all[w_idx]) > 1 else last_alsax - 1.0
			alsax_max = last_alsax + max(1e-3, last_alsax - prev_alsax)
		if alsax_min >= first_alsax:
			next_alsax = bps_alsax_all[w_idx][1] if len(bps_alsax_all[w_idx]) > 1 else first_alsax + 1.0
			alsax_min = first_alsax - max(1e-3, next_alsax - first_alsax)
		bps_alsax = np.concatenate([[-inf], bps_alsax_all[w_idx], [alsax_max]])

		alsax_repr = symbolic_representation(x_norm, bps_alsax)
		alsax_closest = symbolic_representation_closest(x_norm, bps_alsax)
		curve_alsax = curve_breakpoints(bps_alsax)
		if not args.compare_assignments:
			sax_repr = symbolic_representation(x_norm, bps_sax_plot)
			curve_sax = curve_breakpoints(bps_sax_plot)

		time = np.linspace(w_idx + 1, w_idx + x_norm.shape[0], x_norm.shape[0])

		plt.figure(figsize=(12, 4))
		plt.clf()

		plt.subplot(1, 2, 1)
		plt.plot(time, x_norm.flatten(), label="Original time series", lw=3)
		if args.compare_assignments:
			plt.plot(time, alsax_repr.flatten(), label="ALSAX lower", lw=1)
			plt.plot(time, alsax_closest.flatten(), label="ALSAX closest", lw=1)
			plt.title(f"ALSAX assignments on {args.dataset}")
		else:
			plt.plot(time, sax_repr.flatten(), label="SAX representation", lw=1)
			plt.plot(time, alsax_repr.flatten(), label="ALSAX representation", lw=1)
			plt.title(f"ALSAX vs original time series on {args.dataset}")
		plt.legend()
		plt.xlabel("Time step")
		plt.ylabel("Value")

		for bp in bps_alsax[1:]:
			if np.isfinite(bp):
				plt.plot(time, [bp] * x_norm.shape[0], "--", color="gray", lw=1)
		if not args.compare_assignments:
			for bp in bps_sax_plot[1:]:
				if np.isfinite(bp):
					plt.plot(time, [bp] * x_norm.shape[0], "--", color="magenta", lw=1)

		plt.subplot(1, 2, 2)
		alsax_edges = bps_alsax.copy()
		alsax_edges[0] = alsax_min
		alsax_curve_plot = np.concatenate([curve_alsax, [curve_alsax[-1]]])
		plt.step(
			alsax_edges,
			alsax_curve_plot,
			"gray",
			label=f"Breakpoints ALSAX {w_idx}",
			where="post",
		)
		if not args.compare_assignments:
			sax_edges = bps_sax_plot.copy()
			gap = bps_sax[1] - bps_sax[0] if len(bps_sax) > 1 else 1.0
			left_cap = bps_sax[0] - gap
			right_cap = bps_sax[-1] + gap
			sax_edges[0] = left_cap
			sax_edges[-1] = right_cap
			sax_curve_plot = np.concatenate([curve_sax, [curve_sax[-1]]])
			plt.step(
				sax_edges,
				sax_curve_plot,
				"magenta",
				label=f"Breakpoints SAX {w_idx}",
				where="post",
			)
		plt.legend()
		plt.title(f"Breakpoints density approximation on {args.dataset}")
		plt.xlabel("Breakpoint values")
		plt.ylabel("Density approximation")

		if args.save_dir:
			out_name = f"{args.dataset}_win{win}_sample{args.sample_index}_w{w_idx}.png"
			plt.savefig(os.path.join(args.save_dir, out_name), dpi=150, bbox_inches="tight")

		if not args.no_show:
			plt.show()


if __name__ == "__main__":
	main()
