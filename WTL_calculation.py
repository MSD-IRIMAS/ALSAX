import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import glob
import os
from aeon.datasets import load_classification
import numpy as np
from packages.utils import encode_labels
import argparse

from scipy.stats import wilcoxon

def build_paths(base_type, method, win_ratio, filter_ratio, alpha, dataset):
    base_path = os.path.join(
        base_type,
        f"method={method}",
        f"win_ratio={win_ratio}",
        f"filter_ratio={filter_ratio}",
        f"alpha={alpha}",
        dataset
    )
    os.makedirs(base_path, exist_ok=True)
    return base_path

def plot_wtl(ax, x_values, y_values, title, x_label="SAX", y_label="ALSAX",zero_method="pratt"):
    if len(x_values) == 0 or len(y_values) == 0:
        ax.set_title(f"{title} (no data)")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        return

    wins = y_values > x_values
    losses = y_values < x_values
    ties = y_values == x_values

    ax.scatter(x_values[wins], y_values[wins], marker='o', label=f'Win ({wins.sum()})', alpha=0.7)
    ax.scatter(x_values[losses], y_values[losses], marker='x', label=f'Loss ({losses.sum()})', alpha=0.7)
    ax.scatter(x_values[ties], y_values[ties], marker='s', label=f'Tie ({ties.sum()})', alpha=0.7)

    #stats
    try:
        _, p_value = wilcoxon(y_values, x_values,zero_method="pratt")
        p_value_txt = f"{p_value:.2e}"
    except ValueError:
        p_value_txt = "n/a"

    # diagonale
    min_val = min(x_values.min(), y_values.min())
    max_val = max(x_values.max(), y_values.max())
    ax.plot([min_val, max_val], [min_val, max_val], linestyle='--', color='black')

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(f"{title} (Wilcoxon p-value = {p_value_txt})")
    ax.legend()


def collect_metrics_for_method(base_dir, method, win_ratio, filter_ratio, alpha):
    method_path = build_paths(
        os.path.join(base_dir, "Resultats"),
        method,
        win_ratio,
        filter_ratio,
        alpha,
        ""
    )

    files = glob.glob(os.path.join(method_path, "**", "*.csv"), recursive=True)
    if not files:
        files = glob.glob(os.path.join(method_path, "*.csv"))

    if not files:
        raise FileNotFoundError(
            f"Aucun CSV trouvé dans {method_path}. Vérifie method/win_ratio/filter_ratio/alpha."
        )

    data = []
    for f in files:
        df = pd.read_csv(f, sep=r",")
        row = df.iloc[0].copy()
        filename = os.path.basename(f)
        if filename == "metrics.csv":
            dataset_name = os.path.basename(os.path.dirname(f))
        else:
            dataset_name = filename.replace("results_metrics_", "").replace(".csv", "")
        row["dataset_name"] = dataset_name
        data.append(row)

    return pd.DataFrame(data), method_path


def print_high_gap_datasets(df, col_left, col_right, left_label, right_label, threshold=0.3):
    gap = df[col_left] - df[col_right]
    high_gap_mask = gap.abs() > threshold

    left_wins = df.loc[high_gap_mask & (gap > 0), "dataset_name"]
    right_wins = df.loc[high_gap_mask & (gap < 0), "dataset_name"]
    ties = df.loc[high_gap_mask & (gap == 0), "dataset_name"]

    print(f"Datasets with |{col_left} - {col_right}| > {threshold}:")
    print(f"{left_label} wins:")
    for dataset_name in left_wins:
        print(dataset_name)

    print(f"{right_label} wins:")
    for dataset_name in right_wins:
        print(dataset_name)

    if not ties.empty:
        print("Ties:")
        for dataset_name in ties:
            print(dataset_name)


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Calculate WTL metrics for ALSAX vs SAX")
    parser.add_argument("--method", type=str, default="paa", help="Method used (e.g., paa, fra)")
    compare_group = parser.add_mutually_exclusive_group()
    compare_group.add_argument(
        "--compare_methods",
        nargs=2,
        type=str,
        default=None,
        help="Compare two methods directly, e.g. --compare_methods fra paa",
    )
    compare_group.add_argument(
        "--compare_filter_ratios",
        nargs=2,
        type=float,
        default=None,
        help="Compare two filter ratios directly, e.g. --compare_filter_ratios 0.2 0.4",
    )
    parser.add_argument(
        "--representation",
        type=str,
        default="ALSAX",
        choices=["ALSAX", "SAX"],
        help="Representation to compare across methods (ALSAX or SAX)",
    )
    parser.add_argument("--win_ratio", type=float, default=0.8, help="Window ratio used in the method")
    parser.add_argument("--filter_ratio", type=float, default=0.3, help="Filter ratio used in the method")
    parser.add_argument("--alpha", type=int, default=4, help="Alpha value used in the method")
    args = parser.parse_args()

    method = args.method
    win_ratio = args.win_ratio
    filter_ratio = args.filter_ratio
    alpha = args.alpha

    base_dir = os.path.dirname(os.path.abspath(__file__))

    if args.compare_filter_ratios is not None:
        filter_left, filter_right = args.compare_filter_ratios
        representation = args.representation

        df_left, _ = collect_metrics_for_method(base_dir, method, win_ratio, filter_left, alpha)
        df_right, _ = collect_metrics_for_method(base_dir, method, win_ratio, filter_right, alpha)

        method_metrics = [
            "accuracy",
            "f1_macro",
            "precision_macro",
            "recall_macro",
            "balanced_accuracy",
        ]

        left_cols = [f"{representation}_{m}" for m in method_metrics]
        right_cols = [f"{representation}_{m}" for m in method_metrics]

        df_left_subset = df_left[["dataset_name", *left_cols]].copy()
        df_right_subset = df_right[["dataset_name", *right_cols]].copy()

        print(f"Datasets available for filter_ratio={filter_left}: {len(df_left_subset)}")
        print(f"Datasets available for filter_ratio={filter_right}: {len(df_right_subset)}")

        left_suffix = f"_fr{filter_left}"
        right_suffix = f"_fr{filter_right}"

        df_merged = df_left_subset.merge(
            df_right_subset,
            on="dataset_name",
            how="inner",
            suffixes=(left_suffix, right_suffix),
        )

        if df_merged.empty:
            raise ValueError(
                "Aucun dataset commun entre filter_ratio="
                f"{filter_left} et {filter_right} pour method={method}, "
                f"win_ratio={win_ratio}, alpha={alpha}."
            )

        print(
            f"Datasets compared (filter_ratio={filter_left} vs {filter_right}): {len(df_merged)}"
        )

        compare_dir = os.path.join(
            base_dir,
            "Resultats",
            f"compare_filter_ratio={filter_left}_vs_{filter_right}",
            f"method={method}",
            f"win_ratio={win_ratio}",
            f"alpha={alpha}",
            f"representation={representation}",
        )
        os.makedirs(compare_dir, exist_ok=True)
        combined_pdf_path = os.path.join(compare_dir, "WTL_all_metrics.pdf")

        left_acc_col = f"{representation}_accuracy{left_suffix}"
        right_acc_col = f"{representation}_accuracy{right_suffix}"
        print_high_gap_datasets(
            df_merged,
            left_acc_col,
            right_acc_col,
            f"filter_ratio={filter_left}",
            f"filter_ratio={filter_right}",
            threshold=0.3,
        )

        with PdfPages(combined_pdf_path) as pdf_pages:
            for metric in method_metrics:
                left_col = f"{representation}_{metric}{left_suffix}"
                right_col = f"{representation}_{metric}{right_suffix}"

                fig = plt.figure(figsize=(10, 10))
                ax = fig.add_subplot(1, 1, 1)

                plot_wtl(
                    ax,
                    df_merged[left_col],
                    df_merged[right_col],
                    f"{representation} {metric}: filter_ratio={filter_right} (y) vs {filter_left} (x)",
                    x_label=f"{method} filter_ratio={filter_left} ({representation})",
                    y_label=f"{method} filter_ratio={filter_right} ({representation})",
                )

                metric_pdf_path = os.path.join(compare_dir, f"WTL_{metric}.pdf")
                fig.savefig(metric_pdf_path)
                pdf_pages.savefig(fig)
                plt.show()
                plt.close(fig)
    elif args.compare_methods is None:
        wtl_path = build_paths(
            os.path.join(base_dir, "Resultats"),
            method,
            win_ratio,
            filter_ratio,
            alpha,
            ""
        )

        combined_pdf_path = os.path.join(wtl_path, "WTL_all_metrics.pdf")
        df_all, _ = collect_metrics_for_method(base_dir, method, win_ratio, filter_ratio, alpha)

        print_high_gap_datasets(
            df_all,
            "ALSAX_accuracy",
            "SAX_accuracy",
            "ALSAX",
            "SAX",
            threshold=0.3,
        )

        metrics = [
            ("accuracy", "ALSAX_accuracy", "SAX_accuracy"),
            ("f1_macro", "ALSAX_f1_macro", "SAX_f1_macro"),
            ("precision_macro", "ALSAX_precision_macro", "SAX_precision_macro"),
            ("recall_macro", "ALSAX_recall_macro", "SAX_recall_macro"),
            ("balanced_accuracy", "ALSAX_balanced_accuracy", "SAX_balanced_accuracy")
        ]

        with PdfPages(combined_pdf_path) as pdf_pages:
            for name, alsax_col, sax_col in metrics:
                fig = plt.figure(figsize=(10,10))
                ax = fig.add_subplot(1, 1, 1)

                plot_wtl(
                    ax,
                    df_all[sax_col],
                    df_all[alsax_col],
                    name
                )

                metric_pdf_path = os.path.join(wtl_path, f"WTL_{name}.pdf")
                fig.savefig(metric_pdf_path)
                pdf_pages.savefig(fig)
                plt.show()
                plt.close(fig)
    else:
        method_left, method_right = args.compare_methods
        representation = args.representation

        df_left, _ = collect_metrics_for_method(base_dir, method_left, win_ratio, filter_ratio, alpha)
        df_right, _ = collect_metrics_for_method(base_dir, method_right, win_ratio, filter_ratio, alpha)

        method_metrics = [
            "accuracy",
            "f1_macro",
            "precision_macro",
            "recall_macro",
            "balanced_accuracy",
        ]

        left_cols = [f"{representation}_{m}" for m in method_metrics]
        right_cols = [f"{representation}_{m}" for m in method_metrics]

        df_left_subset = df_left[["dataset_name", *left_cols]].copy()
        df_right_subset = df_right[["dataset_name", *right_cols]].copy()

        print(f"Datasets available in {method_left}: {len(df_left_subset)}")
        print(f"Datasets available in {method_right}: {len(df_right_subset)}")

        df_merged = df_left_subset.merge(
            df_right_subset,
            on="dataset_name",
            how="inner",
            suffixes=(f"_{method_left}", f"_{method_right}")
        )

        if df_merged.empty:
            raise ValueError(
                f"Aucun dataset commun entre {method_left} et {method_right} "
                f"pour win_ratio={win_ratio}, filter_ratio={filter_ratio}, alpha={alpha}."
            )

        print(f"Datasets compared ({method_left} vs {method_right}): {len(df_merged)}")

        compare_dir = os.path.join(
            base_dir,
            "Resultats",
            f"compare_{method_left}_vs_{method_right}",
            f"win_ratio={win_ratio}",
            f"filter_ratio={filter_ratio}",
            f"alpha={alpha}",
            f"representation={representation}",
        )
        os.makedirs(compare_dir, exist_ok=True)
        combined_pdf_path = os.path.join(compare_dir, "WTL_all_metrics.pdf")

        left_acc_col = f"{representation}_accuracy_{method_left}"
        right_acc_col = f"{representation}_accuracy_{method_right}"
        print_high_gap_datasets(
            df_merged,
            left_acc_col,
            right_acc_col,
            method_left,
            method_right,
            threshold=0.3,
        )

        with PdfPages(combined_pdf_path) as pdf_pages:
            for metric in method_metrics:
                left_col = f"{representation}_{metric}_{method_left}"
                right_col = f"{representation}_{metric}_{method_right}"

                fig = plt.figure(figsize=(10, 10))
                ax = fig.add_subplot(1, 1, 1)

                plot_wtl(
                    ax,
                    df_merged[left_col],
                    df_merged[right_col],
                    f"{representation} {metric}: {method_right} (y) vs {method_left} (x)",
                    x_label=f"{method_left} ({representation})",
                    y_label=f"{method_right} ({representation})",
                )

                metric_pdf_path = os.path.join(compare_dir, f"WTL_{metric}.pdf")
                fig.savefig(metric_pdf_path)
                pdf_pages.savefig(fig)
                plt.show()
                plt.close(fig)


    '''
        #Je vais voir ce que ça donne entre les datasets balanced et unbalanced
    parent_dir = os.path.dirname(base_dir)
    folder = os.path.join(parent_dir, "data/UCRarchive")

    Dataset = [
        name for name in os.listdir(folder)
        if os.path.isdir(os.path.join(folder, name))
    ]
    Dataset.remove('Missing_value_and_variable_length_datasets_adjusted')

    balanced = []
    unbalanced = []

    for dataset in Dataset:
        x_train, y_train = load_classification(dataset,split='train')
        x_test, y_test = load_classification(dataset,split='test') 
        x_train = np.squeeze(x_train)
        y_train = np.squeeze(y_train)
        x_test = np.squeeze(x_test)
        y_test = np.squeeze(y_test)

        x_train = np.expand_dims(x_train, axis=2)
        x_test = np.expand_dims(x_test, axis=2)

        y_train = encode_labels(y_train)
        y_test = encode_labels(y_test)

        n_classes = len(np.unique(y_train))
        all_labels = np.concatenate([y_train, y_test])
        class_ratios = np.bincount(all_labels, minlength=n_classes) / len(all_labels)
        expected_ratio = 1.0 / n_classes
        is_balanced = np.all(
            (class_ratios >= 0.95 * expected_ratio) &
            (class_ratios <= 1.05 * expected_ratio)
        )

        if is_balanced:
            balanced.append(dataset)
        else:
            unbalanced.append(dataset)
        
    # print("Balanced datasets:", balanced)
    # print("Unbalanced datasets:", unbalanced)

    balanced_files = []
    unbalanced_files = []

    for file in files:
        for dataset in balanced:
            if dataset in file:
                balanced_files.append(file)
        for dataset in unbalanced:
            if dataset in file:
                unbalanced_files.append(file)


    print("Balanced files:", len(balanced_files))
    print("Unbalanced files:", len(unbalanced_files))

    data = []

    for f in unbalanced_files:
        df = pd.read_csv(f, sep=r",")
        data.append(df.iloc[0])

    df_all = pd.DataFrame(data)


    for name, alsax_col, sax_col in metrics:
        fig = plt.figure(figsize=(10,10))
        ax = fig.add_subplot(1, 1, 1)

        plot_wtl(
            ax,
            df_all[sax_col],
            df_all[alsax_col],
            name+" (Unbalanced datasets)"
        )
        plt.savefig(os.path.join(base_dir+'/Resultats/method=paa/win_ratio=0.8/filter_ratio=0.3', f"WTL_unbalanced_{name}.pdf"))
        plt.show()

    data = []

    for f in balanced_files:
        df = pd.read_csv(f, sep=r",")
        data.append(df.iloc[0])

    df_all = pd.DataFrame(data)


    for name, alsax_col, sax_col in metrics:
        fig = plt.figure(figsize=(10,10))
        ax = fig.add_subplot(1, 1, 1)

        plot_wtl(
            ax,
            df_all[sax_col],
            df_all[alsax_col],
            name+" (Balanced datasets)"
        )
        plt.savefig(os.path.join(base_dir+'/Resultats/method=paa/win_ratio=0.8/filter_ratio=0.3', f"WTL_balanced_{name}.pdf"))
        plt.show()
        '''
