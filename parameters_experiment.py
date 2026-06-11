import numpy as np
from sklearn.metrics import accuracy_score , f1_score, precision_score, recall_score, balanced_accuracy_score
from aeon.datasets import load_classification
import pandas as pd
import sys
import os
from math import inf

from scipy.sparse import csr_matrix

try:
    from tqdm.auto import tqdm
except ImportError:
    # Fallback if tqdm is not installed
    def tqdm(iterable, **kwargs):
        return iterable

from collections import defaultdict, Counter
from sklearn.preprocessing import normalize
from scipy.stats import norm
import argparse
import joblib

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    njit = None
    NUMBA_AVAILABLE = False


if NUMBA_AVAILABLE:
    @njit(cache=True, fastmath=True)
    def _paa_windows_znorm_numba(ts, win, paa_size):
        """Compute z-normalized PAA representation for all sliding windows."""
        n = ts.shape[0]
        n_words = n - win + 1

        if n_words <= 0:
            return np.empty((0, paa_size), dtype=np.float64)

        rep_matrix = np.empty((n_words, paa_size), dtype=np.float64)

        for i in range(n_words):
            mean = 0.0
            for k in range(win):
                mean += ts[i + k]
            mean /= win

            var = 0.0
            for k in range(win):
                d = ts[i + k] - mean
                var += d * d

            std = np.sqrt(var / win)
            use_norm = std >= 1e-6
            inv_std = 0.0
            if use_norm:
                inv_std = 1.0 / std

            for j in range(paa_size):
                start = int((j * win) / paa_size)
                end = int(((j + 1) * win) / paa_size)

                if end <= start:
                    end = start + 1
                    if end > win:
                        end = win

                seg_sum = 0.0
                seg_len = end - start

                for k in range(start, end):
                    v = ts[i + k]
                    if use_norm:
                        v = (v - mean) * inv_std
                    seg_sum += v

                if seg_len > 0:
                    rep_matrix[i, j] = seg_sum / seg_len
                else:
                    rep_matrix[i, j] = 0.0

        return rep_matrix


def _sax_words_from_idx_matrix(idx_matrix):
    return [
        ''.join(chr(ord('a') + int(idx)) for idx in row)
        for row in idx_matrix
    ]


def _numba_paa_repr_matrix(ts, win, paa_size):
    ts = np.asarray(ts)

    if not np.issubdtype(ts.dtype, np.number):
        raise TypeError(f"Expected numeric input, got {ts.dtype}")

    if ts.ndim > 1:
        ts = ts.flatten()

    ts = ts.astype(np.float64, copy=False)
    return _paa_windows_znorm_numba(ts, int(win), int(paa_size))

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

def save_experiment(model, model_name, method, win_ratio, filter_ratio, alpha, dataset):
    base_path = build_paths(
        "saved_models",
        method,
        win_ratio,
        filter_ratio,
        alpha,
        dataset
    )

    path = os.path.join(base_path, f"{model_name}.pkl")
    joblib.dump(model, path)

# -----------------------------
# 0. Load UCR dataset with aeon
# -----------------------------

def load_dataset(Dataset):
    X_train, y_train = load_classification(Dataset, split="train")
    X_test, y_test = load_classification(Dataset, split="test")
    
    # Convert to numpy 2D format if needed
    if hasattr(X_train, 'values'):
        X_train = X_train.values
        X_test = X_test.values
    
    return (
            X_train,
            np.asarray(y_train),
            X_test,
            np.asarray(y_test),
        )

class Trend_filters:
    def __init__(self, len_TS, filter_size=None):
        self.len_TS = len_TS

        if filter_size is not None:
            self.filter_size = int(filter_size)    # must be a multiple of 2
        else:
            self.filter_size = int(np.floor(len_TS*(1/4))*2)

        # Guard against invalid kernel sizes: convolution filters must be non-empty.
        if self.filter_size < 2:
            print(f"Warning : filter size is too small for the time series length, got {self.filter_size} for a time series of length {len_TS}. Setting filter size to 2.")
            self.filter_size = 2

        if self.filter_size % 2 != 0:
            self.filter_size += 1

        self.increasing_filter = np.concatenate([-1*np.ones(self.filter_size//2), np.ones(self.filter_size//2)])
        self.decreasing_filter = np.concatenate([np.ones(self.filter_size//2), -1*np.ones(self.filter_size//2)])
        self.peak_filter = self.gaussian_second_derivative(self.filter_size)[1]

    def gaussian_second_derivative(self, n, xmin=-1, xmax=1):  #voir ici s'il faut scale xmin et xmax, idk
        x = np.linspace(xmin, xmax, n)
        phi = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
        phi_dd = (x**2 - 1) * phi
        return x, phi_dd
    
def extract_active_segments(x, filter_size=None, repr='mean'):
    """
    x : 1D time series
    repr : 'mean' | '2_val' | 'full'
    
    Returns:
        dict avec une représentation par filtre
    """
    n = len(x)
    trend_filters = Trend_filters(n, filter_size)

    # Convolutions
    inc = np.convolve(x, trend_filters.increasing_filter, mode='same')
    dec = np.convolve(x, trend_filters.decreasing_filter, mode='same')
    peak = np.convolve(x, trend_filters.peak_filter, mode='same')

    def get_segments(signal):
        segments = []
        i = 0
        n = len(signal)

        while i < n:
            if signal[i] > 0:
                start = i
                while i < n and signal[i] > 0:
                    i += 1
                end = i

                segments.append(x[start:end])
            else:
                i += 1

        return segments

    def represent(segments):
        X = []
        for seg in segments:
            if len(seg) == 0:
                continue

            if repr == 'mean':
                X.append(np.mean(seg))
            elif repr == '2_val':
                X.extend([seg[0], seg[-1]])
            elif repr == 'full':
                X.extend(seg)

        return np.array(X) if repr == 'mean' else X

    return {
        "increasing": represent(get_segments(inc)),
        "decreasing": represent(get_segments(dec)),
        "peak": represent(get_segments(peak))
    }

def z_normalize(ts):
    ts = np.asarray(ts)
    
    if not np.issubdtype(ts.dtype, np.number):
        raise TypeError(f"Expected numeric input, got {ts.dtype}")
    std = np.std(ts)
    if std < 1e-6:
        return ts
    return (ts - np.mean(ts)) / std


def paa(ts, w):
    n = len(ts)
    return np.array([
        np.mean(ts[int(i*n/w):int((i+1)*n/w)])
        for i in range(w)
    ])


def _resolve_filter_size(filter_ratio, window_size):
    if filter_ratio is None:
        return None
    if filter_ratio > 1:
        return int(filter_ratio)
    return int(filter_ratio * window_size)


def fra (ts, w, filter_ratio=None):
    ts = np.asarray(ts)

    if not np.issubdtype(ts.dtype, np.number):
        raise TypeError(f"FRA received non-numeric data: {ts.dtype}")

    filter_size = _resolve_filter_size(filter_ratio, w)
    segments = extract_active_segments(ts, filter_size=filter_size, repr='mean')

    # Fusion des 3 types de filtres
    values = np.concatenate([
        segments["increasing"],
        segments["decreasing"],
        segments["peak"]
    ])

    if len(values) == 0:
        return np.zeros(w)


    values = np.interp(
        np.linspace(0, len(values)-1, w),
        np.arange(len(values)),
        values
    )

    return values


def breakpoints(a):
    return norm.ppf(np.linspace(0, 1, a + 1)[1:-1])


def alsax_breakpoints(X, a):
    all_vals = np.concatenate(X)
    return np.percentile(all_vals, np.linspace(0, 100, a + 1)[1:-1])

def alsax_breakpoints_dataset(X, a, win):
    # Accept both (n_samples, ts_len) and (n_samples, n_channels, ts_len).
    if X.ndim == 2:
        X = X[:, None, :]

    n_windows = X.shape[-1] - win + 1
    quantiles = np.linspace(0, 100, a + 1)[1:-1]
    bps = np.empty((n_windows, a - 1), dtype=float)

    # Breakpoints must be on the same scale as ALSAX word generation,
    # where each sub-window is z-normalized before discretization.
    for i in range(n_windows):
        window_block = X[:, :, i:i+win]

        mean = np.mean(window_block, axis=-1, keepdims=True)
        std = np.std(window_block, axis=-1, keepdims=True)
        safe_std = np.where(std < 1e-6, 1.0, std)
        normed = np.where(std < 1e-6, window_block, (window_block - mean) / safe_std)

        bps[i] = np.percentile(normed.reshape(-1), quantiles)

    return bps  # shape (n_windows, a-1)


def sax_word(ts, w, a,bps, method='paa', filter_ratio=None):
    ts = z_normalize(ts)
    if method == 'paa':
        rep = paa(ts, w)
    elif method == 'fra':
        rep = fra(ts, w, filter_ratio=filter_ratio)

    word = []
    for val in rep:
        idx = np.sum(val > bps)
        word.append(chr(ord('a') + idx))
    return ''.join(word)



def infer_alsax_overflow_mode(vocab_index):
    """Infer token overflow convention from an existing ALSAX vocabulary.

    - 'top': overflow values use a dedicated token prefixed with '>'
    - 'clip': overflow values are mapped to the last breakpoint token
    """
    if vocab_index is None:
        return 'top'

    tokens = vocab_index.keys() if isinstance(vocab_index, dict) else vocab_index
    for token in tokens:
        # ALSAX words are concatenations of multiple symbols. The overflow marker
        # can appear anywhere in the token, not only at position 0.
        if isinstance(token, str) and '>' in token:
            return 'top'

    return 'clip'


def alsax_word(ts, w, a, bps, method='paa', filter_ratio=None, overflow_mode='top'):
    ts = z_normalize(ts)

    if method == 'paa':
        rep = paa(ts, w)
    elif method == 'fra':
        rep = fra(ts, w, filter_ratio=filter_ratio)

    if overflow_mode not in {'top', 'clip'}:
        raise ValueError(f"Invalid overflow_mode={overflow_mode}. Expected 'top' or 'clip'.")

    word = []
    for val in rep:
        # Use right-inclusive binning. For values above the highest breakpoint,
        # keep a dedicated top-bin token (new mode) or clip to last bin (legacy mode).
        idx = int(np.searchsorted(bps, val, side='right'))
        if idx >= len(bps):
            if overflow_mode == 'top':
                word.append(f'>{bps[-1]}')
            else:
                word.append(f'{bps[-1]}')
        else:
            word.append(f'{bps[idx]}')

    return ''.join(word)


def ts_to_bow(ts, win, paa_size, alpha, bps, method='paa', filter_ratio=None):
    if method == 'paa' and NUMBA_AVAILABLE:
        rep_matrix = _numba_paa_repr_matrix(ts, win, paa_size)
        if rep_matrix.shape[0] == 0:
            return []

        bps = np.asarray(bps, dtype=np.float64)
        idx_matrix = np.searchsorted(bps, rep_matrix, side='left')
        return _sax_words_from_idx_matrix(idx_matrix)

    words = []
    for i in range(len(ts) - win + 1):
        sub = ts[i:i+win]
        words.append(sax_word(sub, paa_size, alpha,bps, method, filter_ratio=filter_ratio))
    return words

def ts_to_boew(ts, win, paa_size, alpha, bps, method='paa', filter_ratio=None, overflow_mode='top'):
    if overflow_mode not in {'top', 'clip'}:
        raise ValueError(f"Invalid overflow_mode={overflow_mode}. Expected 'top' or 'clip'.")

    if method == 'paa' and NUMBA_AVAILABLE:
        rep_matrix = _numba_paa_repr_matrix(ts, win, paa_size)
        if rep_matrix.shape[0] == 0:
            return []

        words = []
        for i, rep in enumerate(rep_matrix):
            row_bps = np.asarray(bps[i], dtype=np.float64)
            idx_row = np.searchsorted(row_bps, rep, side='right')

            tokens = []
            for idx in idx_row:
                idx = int(idx)
                if idx >= len(row_bps):
                    if overflow_mode == 'top':
                        tokens.append(f'>{row_bps[-1]}')
                    else:
                        tokens.append(f'{row_bps[-1]}')
                else:
                    tokens.append(f'{row_bps[idx]}')

            words.append(''.join(tokens))

        return words

    words = []

    for i in range(len(ts) - win + 1):
        sub = ts[i:i+win]

        words.append(
            alsax_word(
                sub,
                paa_size,
                alpha,
                bps[i],  
                method,
                filter_ratio,
                overflow_mode=overflow_mode
            )
        )

    return words

class SAXVSM:
    def __init__(self, win, paa_size, alpha, reduction_method='paa',filter_ratio=None):
        self.win = win
        self.paa_size = paa_size
        self.alpha = alpha
        self.reduction_method = reduction_method
        self.filter_ratio = filter_ratio
        self.bps = breakpoints(self.alpha)


    def fit(self, X, y):
        class_bow = defaultdict(list)

        iterator = zip(X, y)
        total = len(y)
        for ts, label in tqdm(iterator, total=total, desc='SAXVSM fit', unit='ts'):
            # Ensure ts is 1D
            if len(ts.shape) > 1:
                ts = ts.flatten()
            class_bow[label].extend(
                ts_to_bow(ts, self.win, self.paa_size, self.alpha, self.bps , self.reduction_method,self.filter_ratio)
            )

        vocab = sorted(set(w for bow in class_bow.values() for w in bow))
        self.vocab_index = {w: i for i, w in enumerate(vocab)}
        self.vocab = vocab

        classes = list(class_bow.keys())
        N = len(classes)

        rows = []
        cols = []
        data = []

        for j, c in enumerate(classes):
            counts = Counter(class_bow[c])
            for w, count in counts.items():
                rows.append(self.vocab_index[w])
                cols.append(j)
                data.append(np.log(1 + count))

        tf = csr_matrix((data, (rows, cols)), shape=(len(vocab), N))

        df = np.array((tf > 0).sum(axis=1)).ravel()
        idf = np.log(N / (df + 1e-12))

        tfidf = tf.multiply(idf[:, None])
        tfidf = normalize(tfidf, axis=0)

        self.classes_ = classes
        self.class_matrix = tfidf

        self.class_vecs = {
            c: tfidf[:, j]
            for j, c in enumerate(classes)
        }

    def transform(self, ts):
        # Ensure ts is 1D
        if len(ts.shape) > 1:
            ts = ts.flatten()
        
        bow = ts_to_bow(ts, self.win, self.paa_size, self.alpha, self.bps , self.reduction_method,self.filter_ratio)
        counts = Counter(bow)

        indices = []
        data = []

        for w, count in counts.items():
            if w in self.vocab_index:
                indices.append(self.vocab_index[w])
                data.append(count)

        vec = csr_matrix((data, ([0]*len(indices), indices)), shape=(1, len(self.vocab)))

        return normalize(vec.reshape(1, -1))[0]

    def predict(self, ts):
        vec = self.transform(ts)

        class_matrix = getattr(self, 'class_matrix', None)
        classes = getattr(self, 'classes_', None)
        if class_matrix is not None and classes is not None:
            scores = vec.dot(class_matrix)
            if hasattr(scores, 'A1'):
                scores = scores.A1
            elif hasattr(scores, 'toarray'):
                scores = scores.toarray().ravel()
            else:
                scores = np.asarray(scores).ravel()
            return classes[int(np.argmax(scores))]

        best_label = None
        best_score = -inf

        for c, v in self.class_vecs.items():
            score = vec.dot(v)[0, 0]
            if score > best_score:
                best_score = score
                best_label = c

        return best_label
    
    
class ALSAXVSM:
    def __init__(self, win, paa_size, alpha, X, reduction_method='paa',filter_ratio=None):
        self.win = win
        self.paa_size = paa_size
        self.alpha = alpha
        self.X = X
        self.reduction_method = reduction_method
        self.filter_ratio = filter_ratio
        self.overflow_mode = 'top'
        self.bps = alsax_breakpoints_dataset(self.X, self.alpha, win)  

    def fit(self, y):
        class_bow = defaultdict(list)

        iterator = zip(self.X, y)
        total = len(y)
        for ts, label in tqdm(iterator, total=total, desc='ALSAXVSM fit', unit='ts'):
            # Ensure ts is 1D
            if len(ts.shape) > 1:
                ts = ts.flatten()
            class_bow[label].extend(
                ts_to_boew(
                    ts,
                    self.win,
                    self.paa_size,
                    self.alpha,
                    self.bps,
                    self.reduction_method,
                    self.filter_ratio,
                    overflow_mode=self.overflow_mode,
                )
            )

        vocab = sorted(set(w for bow in class_bow.values() for w in bow))
        self.vocab_index = {w: i for i, w in enumerate(vocab)}
        self.vocab = vocab

        classes = list(class_bow.keys())
        N = len(classes)

        rows = []
        cols = []
        data = []

        for j, c in enumerate(classes):
            counts = Counter(class_bow[c])
            for w, count in counts.items():
                rows.append(self.vocab_index[w])
                cols.append(j)
                data.append(np.log(1 + count))

        tf = csr_matrix((data, (rows, cols)), shape=(len(vocab), N))

        df = np.array((tf > 0).sum(axis=1)).ravel()
        idf = np.log(N / (df + 1e-12))

        tfidf = tf.multiply(idf[:, None])
        tfidf = normalize(tfidf, axis=0)

        self.classes_ = classes
        self.class_matrix = tfidf

        self.class_vecs = {
            c: tfidf[:, j]
            for j, c in enumerate(classes)
        }

    def transform(self, ts):
        # Ensure ts is 1D
        if len(ts.shape) > 1:
            ts = ts.flatten()

        # Backward compatibility for legacy pickled models that used clipped overflow tokens.
        overflow_mode = getattr(self, 'overflow_mode', None)
        if overflow_mode is None:
            overflow_mode = infer_alsax_overflow_mode(getattr(self, 'vocab_index', None))

        bow = ts_to_boew(
            ts,
            self.win,
            self.paa_size,
            self.alpha,
            self.bps,
            self.reduction_method,
            self.filter_ratio,
            overflow_mode=overflow_mode,
        )
        counts = Counter(bow)

        indices = []
        data = []

        for w, count in counts.items():
            if w in self.vocab_index:
                indices.append(self.vocab_index[w])
                data.append(count)

        vec = csr_matrix((data, ([0]*len(indices), indices)), shape=(1, len(self.vocab)))

        return normalize(vec.reshape(1, -1))[0]

    def predict(self, ts):
        vec = self.transform(ts)

        class_matrix = getattr(self, 'class_matrix', None)
        classes = getattr(self, 'classes_', None)
        if class_matrix is not None and classes is not None:
            scores = vec.dot(class_matrix)
            if hasattr(scores, 'A1'):
                scores = scores.A1
            elif hasattr(scores, 'toarray'):
                scores = scores.toarray().ravel()
            else:
                scores = np.asarray(scores).ravel()
            return classes[int(np.argmax(scores))]

        best_label = None
        best_score = -inf

        for c, v in self.class_vecs.items():
            score = vec.dot(v)[0, 0]
            # print(f"Score for class {c}: {score}")
            # print(f"Vector for class {c}: {v}")
            # print(f"Input vector: {vec}")
            if score > best_score:
                best_score = score
                best_label = c

        return best_label
    
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAX/ALSAX experiment")

    parser.add_argument("--dataset", type=str, default="Symbols",
                        help="Nom du dataset UCR")
    parser.add_argument("--method", type=str, default="paa",
                        choices=["paa", "fra"])
    parser.add_argument("--win_ratio", type=float, default=0.2,
                        help="Ratio de la longueur des TS pour la fenêtre")
    parser.add_argument("--alpha", type=int, default=4)
    parser.add_argument(
        "--filter_ratio",
        type=float,
        default=None,
        help="If <= 1, treated as ratio of window size; if > 1, treated as fixed filter size.",
    )

    args = parser.parse_args()

    Dataset = args.dataset
    method = args.method
    alpha = args.alpha
    filter_ratio = args.filter_ratio

    # print(f"Loading {Dataset} dataset with aeon...")
    X_train, y_train, X_test, y_test = load_dataset(Dataset)

    # print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    # print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

    win = int(X_train.shape[-1] * args.win_ratio)
    paa_size = max(1, win // 4)

    # print(f"Computed window size: {win}")


    model = SAXVSM(
    win=win,        # sliding window
    paa_size=paa_size,    # PAA segments
    alpha=alpha,       # alphabet size
    reduction_method=method,
    filter_ratio=filter_ratio
    )

    model1 = ALSAXVSM(
    win=win,        # sliding window
    paa_size=paa_size,    # PAA segments
    alpha=alpha,       # alphabet size
    X=X_train,      # training data for breakpoints
    reduction_method=method,
    filter_ratio=filter_ratio
    )

    # print("Training...")
    model.fit(X_train,y_train)
    model1.fit(y_train)

    save_experiment(
        model,
        f"SAXVSM",
        method,
        args.win_ratio,
        filter_ratio,
        alpha,
        Dataset
    )

    save_experiment(
        model1,
        f"ALSAXVSM",
        method,
        args.win_ratio,
        filter_ratio,
        alpha,
        Dataset
    )   

    # print(f'SAXVSM vocab size: {len(model.vocab)}')
    # print(f'ALSAXVSM vocab size: {len(model1.vocab)}')

    # print("Testing...")
    y_pred = [model.predict(ts) for ts in X_test]
    y1_pred = [model1.predict(ts) for ts in X_test] 

    # print(y_pred[:10])
    # print(y1_pred[:10])
    # print(y_test[:10])

    acc = accuracy_score(y_test, y_pred)
    acc1 = accuracy_score(y_test, y1_pred)

    # print(f"Accuracy (SAXVSM): {acc:.4f}")
    # print(f"Accuracy (ALSAXVSM): {acc1:.4f}")

    metrics = {
    "ALSAX_accuracy": accuracy_score(y_test, y1_pred),
    "ALSAX_f1_macro": f1_score(y_test, y1_pred, average="macro"),
    "ALSAX_precision_macro": precision_score(y_test, y1_pred, average="macro"),
    "ALSAX_recall_macro": recall_score(y_test, y1_pred, average="macro"),
    "ALSAX_balanced_accuracy": balanced_accuracy_score(y_test, y1_pred),

    "SAX_accuracy": accuracy_score(y_test, y_pred),
    "SAX_f1_macro": f1_score(y_test, y_pred, average="macro"),
    "SAX_precision_macro": precision_score(y_test, y_pred, average="macro"),
    "SAX_recall_macro": recall_score(y_test, y_pred, average="macro"),
    "SAX_balanced_accuracy": balanced_accuracy_score(y_test, y_pred)
    }

    results_path = build_paths(
        "Resultats",
        method,
        args.win_ratio,
        filter_ratio,
        alpha,
        Dataset
    )

    df = pd.DataFrame([metrics])
    df.to_csv(os.path.join(results_path, "metrics.csv"), index=False)

