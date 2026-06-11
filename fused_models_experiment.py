"""
Fused models experiment for intra-family fusion on UCR datasets.

This experiment fuses multiple SAX models together OR multiple ALSAX models
together across different filter_ratio values (typically for method=fra).
"""

import os
import re
import argparse
import joblib
import pandas as pd
from sklearn.metrics import (
	accuracy_score,
	f1_score,
	precision_score,
	recall_score,
	balanced_accuracy_score,
)

try:
	from tqdm.auto import tqdm
except ImportError:
	def tqdm(iterable, **kwargs):
		return iterable

from combined_models import fuse_vocabularies

try:
	from parameters_experiment import load_dataset, SAXVSM, ALSAXVSM
except ImportError as e:
	try:
		from Empirical_SAX.parameters_experiment import load_dataset, SAXVSM, ALSAXVSM
	except ImportError:
		print(f"Error importing from parameters_experiment: {e}")
		print("Make sure parameters_experiment.py is available")
		exit(1)


def _extract_filter_ratio(path):
	match = re.search(r"filter_ratio=([^/]+)", path)
	if not match:
		return None
	return match.group(1)


def _extract_param(path, param_name):
	match = re.search(rf"{re.escape(param_name)}=([^/]+)", path)
	if not match:
		return None
	return match.group(1)


def _ratio_key(value):
	if value is None:
		return (1, "")
	try:
		return (0, float(value))
	except ValueError:
		return (1, value)


def find_family_models(
	dataset_name,
	model_type,
	saved_models_root="saved_models",
	method="fra",
	filter_ratios=None,
	win_ratio=None,
	alpha=None,
):
	"""
	Find model paths for a dataset and a single family (SAX or ALSAX).

	Returns a list of tuples: (filter_ratio, model_path).
	Searches across multiple repository structures:
	  - saved_models/method=<method>/.../<dataset>/ 
	  - saved_models/filter_ratio=X/<dataset>/ (legacy, method-agnostic)
	"""
	if model_type not in {"sax", "alsax"}:
		raise ValueError("model_type must be 'sax' or 'alsax'")

	target_filename = "SAXVSM.pkl" if model_type == "sax" else "ALSAXVSM.pkl"
	allowed = None
	if filter_ratios:
		allowed = {str(r).strip() for r in filter_ratios if str(r).strip()}

	candidates = []
	for dirpath, _, filenames in os.walk(saved_models_root):
		# Must have the target model file
		if target_filename not in filenames:
			continue

		# Dataset folder must match
		if os.path.basename(dirpath) != dataset_name:
			continue

		# Extract filter_ratio from path
		ratio = _extract_filter_ratio(dirpath)
		if ratio is None:
			continue  # Skip if no filter_ratio found

		# Filter by win_ratio if specified
		if win_ratio is not None:
			path_win_ratio = _extract_param(dirpath, "win_ratio")
			if path_win_ratio != str(win_ratio):
				continue

		# Filter by alpha if specified
		if alpha is not None:
			path_alpha = _extract_param(dirpath, "alpha")
			if path_alpha != str(alpha):
				continue

		# Filter by method if specified
		# Accept if:
		#   - path contains method=<method>, OR
		#   - method is specified but path is in legacy filter_ratio=X structure (no method= labels)
		if method is not None:
			has_method_label = f"method={method}" in dirpath
			is_legacy = "method=" not in dirpath  # Legacy: no method labels in path
			if not (has_method_label or is_legacy):
				continue  # Reject: has different method label

		# Filter by allowed ratios
		if allowed is not None and ratio not in allowed:
			continue

		candidates.append((ratio, os.path.join(dirpath, target_filename)))

	candidates.sort(key=lambda x: _ratio_key(x[0]))
	return candidates


def load_model(path):
	"""Load a pickled SAX/ALSAX model with class registration for joblib."""
	import __main__

	__main__.SAXVSM = SAXVSM
	__main__.ALSAXVSM = ALSAXVSM
	return joblib.load(path)


def save_fused_model(fused_model, output_root, dataset_name, model_type, method):
	"""Persist a fused model under a dataset-specific folder."""
	method_value = method if method is not None else "any"
	model_dir = os.path.join(
		output_root,
		f"model_type={model_type}",
		f"method={method_value}",
		dataset_name,
	)
	os.makedirs(model_dir, exist_ok=True)
	model_path = os.path.join(model_dir, f"FUSED_{model_type.upper()}VSM.pkl")
	joblib.dump(fused_model, model_path)
	return model_path


def fuse_many_models(models):
	"""
	Fuse a list of fitted models into one model.

	Uses an incremental weighted merge so each new model contributes equally
	to the running average before normalization inside fuse_vocabularies.
	"""
	if not models:
		raise ValueError("No models to fuse.")
	if len(models) == 1:
		return models[0]

	merged = models[0]
	for n_models, current in enumerate(models[1:], start=2):
		merged = fuse_vocabularies(
			model_1=merged,
			model_2=current,
			model_1_weight=(n_models - 1) / n_models,
			model_2_weight=1.0 / n_models,
		)
	return merged


def compute_metrics(y_true, y_pred, prefix):
	return {
		f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
		f"{prefix}_f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
		f"{prefix}_precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
		f"{prefix}_recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
		f"{prefix}_balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
	}


def test_fused_family_on_dataset(dataset_name, model_infos, model_type):
	"""Evaluate fused same-family model and individual baselines."""
	try:
		_, _, X_test, y_test = load_dataset(dataset_name)
	except Exception as e:
		print(f"Error loading dataset {dataset_name}: {e}")
		return None, None

	models = [load_model(path) for _, path in model_infos]
	fused_model = fuse_many_models(models)
	y_pred_fused = [fused_model.predict(ts) for ts in tqdm(X_test, desc=f"Fused {model_type.upper()} {dataset_name}", unit="ts")]

	metrics = {
		"dataset": dataset_name,
		"family": model_type,
		"n_models": len(models),
		"filter_ratios": ",".join([str(r) for r, _ in model_infos]),
		"fused_vocab_size": len(getattr(fused_model, "vocab", [])),
	}
	metrics.update(compute_metrics(y_test, y_pred_fused, "fused"))

	single_accuracies = []
	for ratio, model in zip([r for r, _ in model_infos], models):
		y_pred_single = [model.predict(ts) for ts in X_test]
		single_acc = accuracy_score(y_test, y_pred_single)
		single_accuracies.append(single_acc)
		metrics[f"single_{ratio}_accuracy"] = single_acc

	metrics["single_mean_accuracy"] = float(sum(single_accuracies) / len(single_accuracies))
	metrics["single_best_accuracy"] = float(max(single_accuracies))
	return metrics, fused_model


def parse_filter_ratios(raw):
	if not raw:
		return None
	values = [x.strip() for x in raw.split(",") if x.strip()]
	return values if values else None


def main():
	parser = argparse.ArgumentParser(
		description="Fuse multiple SAX or ALSAX models across filter_ratio values"
	)
	parser.add_argument("--datasets-list", type=str, default="data/datasets_list", help="Path to UCR datasets list file")
	parser.add_argument("--saved-models", type=str, default="saved_models", help="Root directory for saved models")
	parser.add_argument("--output", type=str, default="fused_models_experiment/results/fused_models_results.csv", help="Output CSV file for results")
	parser.add_argument("--fused-models-dir", type=str, default="fused_models_experiment/saved_models", help="Directory where fused models are saved")
	parser.add_argument("--model-type", type=str, default="sax", choices=["sax", "alsax"], help="Family to fuse: sax or alsax")
	parser.add_argument("--method", type=str, default="fra", help="Restrict search to method=<value> (set empty to disable)")
	parser.add_argument("--filter-ratios", type=str, default=None, help="Comma-separated filter ratios to include, e.g. 0.2,0.4,0.5")
	parser.add_argument("--win-ratio", type=str, default=None, help="Restrict search to win_ratio=<value>, e.g. 0.8")
	parser.add_argument("--alpha", type=str, default=None, help="Restrict search to alpha=<value>, e.g. 4")
	parser.add_argument("--min-models", type=int, default=1, help="Required models per filter_ratio (if --filter-ratios specified) or total models (if not)")
	args = parser.parse_args()

	output_dir = os.path.dirname(args.output)
	if output_dir:
		os.makedirs(output_dir, exist_ok=True)
	os.makedirs(args.fused_models_dir, exist_ok=True)

	method = args.method if args.method else None
	selected_ratios = parse_filter_ratios(args.filter_ratios)
	selected_win_ratio = args.win_ratio if args.win_ratio else None
	selected_alpha = args.alpha if args.alpha else None

	if not os.path.exists(args.datasets_list):
		print(f"Datasets list file not found: {args.datasets_list}")
		exit(1)

	with open(args.datasets_list) as f:
		datasets = [line.strip() for line in f if line.strip()]

	print(f"Found {len(datasets)} datasets to process")
	print(
		f"Family: {args.model_type.upper()} | method={method} | "
		f"win_ratio={selected_win_ratio} | alpha={selected_alpha} | filter_ratios={selected_ratios}"
	)
	if selected_ratios:
		print(f"Constraint: at least {args.min_models} model(s) per requested filter_ratio")
	else:
		print(f"Constraint: at least {args.min_models} total model(s)")

	results = []
	failed = []
	skipped = []

	for dataset_name in tqdm(datasets, desc="Processing datasets"):
		model_infos = find_family_models(
			dataset_name=dataset_name,
			model_type=args.model_type,
			saved_models_root=args.saved_models,
			method=method,
			filter_ratios=selected_ratios,
			win_ratio=selected_win_ratio,
			alpha=selected_alpha,
		)

		# Check constraint: if filter_ratios were specified, ensure all are present with >= min_models copies each.
		# Otherwise, just check total count.
		if selected_ratios:
			# Count models per requested ratio
			ratio_counts = {}
			for ratio, _ in model_infos:
				ratio_counts[ratio] = ratio_counts.get(ratio, 0) + 1
			# Check that all requested ratios are present and have enough models
			missing_ratios = [r for r in selected_ratios if r not in ratio_counts]
			insufficient_ratios = [r for r, count in ratio_counts.items() if count < args.min_models]
			if missing_ratios or insufficient_ratios:
				skipped.append(dataset_name)
				continue
		else:
			# No specific filter_ratios: just check minimum total count
			if len(model_infos) < args.min_models:
				skipped.append(dataset_name)
				continue

		try:
			print(f"\nLoading {len(model_infos)} {args.model_type.upper()} models for {dataset_name}...")
			print(f"filter_ratios: {[r for r, _ in model_infos]}")
			metrics, fused_model = test_fused_family_on_dataset(dataset_name, model_infos, args.model_type)
			if metrics is not None:
				save_fused_model(fused_model, args.fused_models_dir, dataset_name, args.model_type, method)
				results.append(metrics)
				print(
					f"{dataset_name}: Fused Acc={metrics['fused_accuracy']:.4f}, "
					f"Single mean={metrics['single_mean_accuracy']:.4f}, "
					f"Single best={metrics['single_best_accuracy']:.4f}"
				)
		except Exception as e:
			print(f"Error processing {dataset_name}: {e}")
			failed.append(dataset_name)

	if results:
		df = pd.DataFrame(results)
		df.to_csv(args.output, index=False)
		print(f"\nResults saved to {args.output}")
		print("\nSummary:")
		print(f"  Processed: {len(results)}/{len(datasets)}")
		print(f"  Failed: {len(failed)}/{len(datasets)}")
		if selected_ratios:
			print(f"  Skipped (missing ratios or insufficient models per ratio): {len(skipped)}/{len(datasets)}")
		else:
			print(f"  Skipped (< {args.min_models} total model(s)): {len(skipped)}/{len(datasets)}")
		print("\nAverage metrics:")
		print(f"  Fused Accuracy: {df['fused_accuracy'].mean():.4f}")
		print(f"  Single Mean Accuracy: {df['single_mean_accuracy'].mean():.4f}")
		print(f"  Single Best Accuracy: {df['single_best_accuracy'].mean():.4f}")
	else:
		print("No results to save")

	if failed:
		print(f"\nFailed datasets ({len(failed)}):")
		for d in failed[:10]:
			print(f"  - {d}")
		if len(failed) > 10:
			print(f"  ... and {len(failed) - 10} more")

	if skipped:
		if selected_ratios:
			print(f"\nSkipped datasets - missing required filter_ratios or insufficient per-ratio models ({len(skipped)}):")
		else:
			print(f"\nSkipped datasets - not enough total models ({len(skipped)}):")
		for d in skipped[:10]:
			print(f"  - {d}")
		if len(skipped) > 10:
			print(f"  ... and {len(skipped) - 10} more")


if __name__ == "__main__":
	main()
