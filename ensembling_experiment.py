"""
Ensemble experiment for testing SAX/ALSAX ensemble on UCR datasets.

This module provides utilities to run ensemble experiments across all UCR datasets
using pre-trained SAXVSM and ALSAXVSM models.
"""

import os
from pathlib import Path
import pandas as pd
from sklearn.metrics import (
	accuracy_score, f1_score, precision_score, recall_score, balanced_accuracy_score
)
import joblib
import argparse

try:
	from tqdm.auto import tqdm
except ImportError:
	def tqdm(iterable, **kwargs):
		return iterable

# Import combined models
from combined_models import SAXALSAXVSMEnsemble

# Import parameters_experiment for load_dataset and classes
try:
	from parameters_experiment import load_dataset, SAXVSM, ALSAXVSM
except ImportError as e:
	try:
		from Empirical_SAX.parameters_experiment import load_dataset, SAXVSM, ALSAXVSM
	except ImportError:
		print(f"Error importing from parameters_experiment: {e}")
		print("Make sure parameters_experiment.py is available")
		exit(1)


def find_models(dataset_name, saved_models_root="saved_models"):
	"""
	Find SAX and ALSAX models for a given dataset.
	Returns (sax_path, alsax_path) or (None, None) if not found.
	
	Parameters
	----------
	dataset_name : str
		Name of the dataset to find models for
	saved_models_root : str
		Root directory for saved models
	
	Returns
	-------
	sax_path, alsax_path : tuple
		Paths to SAX and ALSAX model files, or None if not found
	"""
	sax_path = None
	alsax_path = None
	
	for dirpath, _, filenames in os.walk(saved_models_root):
		if dataset_name in dirpath:
			for filename in filenames:
				if filename == "ALSAXVSM.pkl":
					alsax_path = os.path.join(dirpath, filename)
				elif filename == "SAXVSM.pkl":
					sax_path = os.path.join(dirpath, filename)
			
			if sax_path is not None and alsax_path is not None:
				return sax_path, alsax_path
	
	return sax_path, alsax_path


def build_paths(base_type, method, win_ratio, filter_ratio, alpha, dataset):
	return os.path.join(
		base_type,
		f"method={method}",
		f"win_ratio={win_ratio}",
		f"filter_ratio={filter_ratio}",
		f"alpha={alpha}",
		dataset,
	)


def get_experiment_paths(base_dir, method, win_ratio, filter_ratio, alpha):
	results_dir = Path(base_dir) / "results" / f"method={method}" / f"win_ratio={win_ratio}" / f"filter_ratio={filter_ratio}" / f"alpha={alpha}"
	models_dir = Path(base_dir) / "saved_models" / f"method={method}" / f"win_ratio={win_ratio}" / f"filter_ratio={filter_ratio}" / f"alpha={alpha}"
	results_dir.mkdir(parents=True, exist_ok=True)
	models_dir.mkdir(parents=True, exist_ok=True)
	return results_dir, models_dir


def load_models(sax_path, alsax_path):
	"""
	Load SAX and ALSAX models from pickled files.
	
	Parameters
	----------
	sax_path : str
		Path to SAXVSM pickle file
	alsax_path : str
		Path to ALSAXVSM pickle file
	
	Returns
	-------
	sax_model, alsax_model : tuple
		Loaded models ready for inference
	"""
	# Register classes for unpickling
	import __main__
	__main__.SAXVSM = SAXVSM
	__main__.ALSAXVSM = ALSAXVSM
	
	sax_model = joblib.load(sax_path)
	alsax_model = joblib.load(alsax_path)
	
	return sax_model, alsax_model


def save_ensemble_model(ensemble_model, output_root, dataset_name):
	"""Persist a fitted ensemble model under a dataset-specific folder."""
	model_dir = os.path.join(output_root, dataset_name)
	os.makedirs(model_dir, exist_ok=True)
	model_path = os.path.join(model_dir, "SAXALSAXVSMEnsemble.pkl")
	joblib.dump(ensemble_model, model_path)
	return model_path


def test_ensemble_on_dataset(dataset_name, sax_model, alsax_model, strategy="soft", sax_weight=0.5, alsax_weight=0.5):
	"""
	Test ensemble on a single dataset.
	
	Parameters
	----------
	dataset_name : str
		Name of the UCR dataset
	sax_model
		Fitted SAXVSM model
	alsax_model
		Fitted ALSAXVSM model
	strategy : str
		Ensemble strategy: 'soft' (weighted scores) or 'hard' (weighted votes)
	sax_weight : float
		Weight for SAX model
	alsax_weight : float
		Weight for ALSAX model
	
	Returns
	-------
	metrics, ensemble : tuple
		Metrics dictionary and fitted ensemble model
	"""
	try:
		X_train, y_train, X_test, y_test = load_dataset(dataset_name)
	except Exception as e:
		print(f"Error loading dataset {dataset_name}: {e}")
		return None, None
	
	# Create and test ensemble
	ensemble = SAXALSAXVSMEnsemble(
		sax_model=sax_model,
		alsax_model=alsax_model,
		sax_weight=sax_weight,
		alsax_weight=alsax_weight,
		strategy=strategy
	)
	
	# Make predictions on test set
	y_pred_ensemble = [ensemble.predict(ts) for ts in tqdm(X_test, desc=f"Ensemble {dataset_name}", unit="ts")]
	
	# Compute metrics
	metrics = {
		"dataset": dataset_name,
		"ensemble_accuracy": accuracy_score(y_test, y_pred_ensemble),
		"ensemble_f1_macro": f1_score(y_test, y_pred_ensemble, average="macro", zero_division=0),
		"ensemble_precision_macro": precision_score(y_test, y_pred_ensemble, average="macro", zero_division=0),
		"ensemble_recall_macro": recall_score(y_test, y_pred_ensemble, average="macro", zero_division=0),
		"ensemble_balanced_accuracy": balanced_accuracy_score(y_test, y_pred_ensemble),
	}
	
	# Also test individual models for comparison
	y_pred_sax = [sax_model.predict(ts) for ts in X_test]
	y_pred_alsax = [alsax_model.predict(ts) for ts in X_test]
	
	metrics.update({
		"sax_accuracy": accuracy_score(y_test, y_pred_sax),
		"sax_f1_macro": f1_score(y_test, y_pred_sax, average="macro", zero_division=0),
		"alsax_accuracy": accuracy_score(y_test, y_pred_alsax),
		"alsax_f1_macro": f1_score(y_test, y_pred_alsax, average="macro", zero_division=0),
	})
	
	return metrics, ensemble


def main():
	"""Main function to run ensemble experiment on all UCR datasets."""
	parser = argparse.ArgumentParser(description="Test ensemble on UCR datasets")
	parser.add_argument("--method", type=str, default="fra",
						help="Method used to train source models (e.g. fra, paa)")
	parser.add_argument("--win-ratio", type=float, default=0.5,
						help="Window ratio used to train source models")
	parser.add_argument("--filter-ratio", type=float, default=0.5,
						help="Filter ratio used to train source models")
	parser.add_argument("--alpha", type=int, default=4,
						help="Alpha used to train source models")
	parser.add_argument("--datasets-list", type=str, default="data/datasets_list",
						help="Path to UCR datasets list file")
	parser.add_argument("--saved-models", type=str, default="saved_models",
						help="Root directory for saved models")
	parser.add_argument("--strategy", type=str, default="soft", choices=["soft", "hard"],
						help="Ensemble strategy: soft (weighted scores) or hard (weighted votes)")
	parser.add_argument("--sax-weight", type=float, default=0.5,
						help="Weight for SAX model")
	parser.add_argument("--alsax-weight", type=float, default=0.5,
						help="Weight for ALSAX model")
	
	args = parser.parse_args()
	experiment_results_dir, experiment_models_dir = get_experiment_paths(
		os.path.dirname(os.path.abspath(__file__)),
		args.method,
		args.win_ratio,
		args.filter_ratio,
		args.alpha,
	)
	output_path = experiment_results_dir / "ensemble_results.csv"

	# Load dataset names
	if not os.path.exists(args.datasets_list):
		print(f"Datasets list file not found: {args.datasets_list}")
		exit(1)
	
	with open(args.datasets_list) as f:
		datasets = [line.strip() for line in f if line.strip()]
	
	print(f"Found {len(datasets)} datasets to process")
	
	results = []
	failed = []
	skipped = []
	
	for dataset_name in tqdm(datasets, desc="Processing datasets"):
		exact_model_root = build_paths(
			args.saved_models,
			args.method,
			args.win_ratio,
			args.filter_ratio,
			args.alpha,
			dataset_name,
		)
		sax_path = os.path.join(exact_model_root, "SAXVSM.pkl")
		alsax_path = os.path.join(exact_model_root, "ALSAXVSM.pkl")
		
		if not os.path.exists(sax_path) or not os.path.exists(alsax_path):
			skipped.append(dataset_name)
			continue
		
		try:
			print(f"\nLoading models for {dataset_name}...")
			sax_model, alsax_model = load_models(sax_path, alsax_path)
			
			print(f"Testing ensemble on {dataset_name}...")
			metrics, ensemble_model = test_ensemble_on_dataset(
				dataset_name, sax_model, alsax_model,
				strategy=args.strategy,
				sax_weight=args.sax_weight,
				alsax_weight=args.alsax_weight
			)
			
			if metrics is not None:
				save_ensemble_model(ensemble_model, str(experiment_models_dir), dataset_name)
				results.append(metrics)
				print(f"✓ {dataset_name}: Ensemble Acc={metrics['ensemble_accuracy']:.4f}, "
					  f"SAX Acc={metrics['sax_accuracy']:.4f}, ALSAX Acc={metrics['alsax_accuracy']:.4f}")
		
		except Exception as e:
			print(f"✗ Error processing {dataset_name}: {e}")
			failed.append(dataset_name)
	
	# Save results
	if results:
		df = pd.DataFrame(results)
		df.to_csv(output_path, index=False)
		print(f"\nResults saved to {output_path}")
		print(f"\nSummary:")
		print(f"  Processed: {len(results)}/{len(datasets)}")
		print(f"  Failed: {len(failed)}/{len(datasets)}")
		print(f"  Skipped (missing models): {len(skipped)}/{len(datasets)}")
		print(f"\nAverage metrics:")
		print(f"  Ensemble Accuracy: {df['ensemble_accuracy'].mean():.4f}")
		print(f"  SAX Accuracy: {df['sax_accuracy'].mean():.4f}")
		print(f"  ALSAX Accuracy: {df['alsax_accuracy'].mean():.4f}")
	else:
		print("No results to save")
	
	if failed:
		print(f"\nFailed datasets ({len(failed)}):")
		for d in failed[:10]:
			print(f"  - {d}")
		if len(failed) > 10:
			print(f"  ... and {len(failed) - 10} more")

	if skipped:
		print(f"\nSkipped datasets - missing models ({len(skipped)}):")
		for d in skipped[:10]:
			print(f"  - {d}")
		if len(skipped) > 10:
			print(f"  ... and {len(skipped) - 10} more")


if __name__ == "__main__":
	main()
