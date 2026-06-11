import numpy as np 
import matplotlib.pyplot as plt
import torch
from aeon.transformations.collection.dictionary_based import PAA as PAA_from_aeon


class PAA_aeon:
    def __init__(self, n_segments):
        self.paa = PAA_from_aeon(n_segments)
        self.n_segments = n_segments
    
    def fit_transform(self, X):
        n ,_ , _, _= X.shape
        if not isinstance(X, np.ndarray):
            X = X.numpy()
        X = torch.tensor(np.array([self.paa.fit_transform(X[i]) for i in range(n)]))
        return X
  
    def transform(self, X):
        if not isinstance(X, np.ndarray):
            X = X.numpy()
        return self.paa.transform(X)

class PAA:      
    def __init__(self, n_segments):
        self.n_segments = n_segments
    
    def fit_transform(self, X):
        n_samples, n_windows, n_features, series_length = X.shape
        # print(X.shape)
        segment_size = series_length // self.n_segments
        # print(f'segment_size = {segment_size}')

        X_reduced = torch.zeros((n_samples,n_windows, n_features, self.n_segments))

        for i in range(self.n_segments):
            start = i * segment_size
            end = start + segment_size
            # print(f'X[:, :,:, {start}:{end}] = {X[:, :, :,start:end]}')
            X_reduced[:, :, :, i] = torch.mean(X[:, :, :, start:end], axis=3)
            # print(f'X_reduced[:, :, :, {i}] = {X_reduced[:, :, :, i]}')

        return X_reduced

class Trend_filters:
    def __init__(self, len_TS, filter_size=None):
        self.len_TS = len_TS

        if filter_size is not None:
            self.filter_size = filter_size    #must be a multiple of 2
        else:
            self.filter_size = int(np.floor(len_TS*(1/4))*2)
            if self.filter_size < 2:
                print(f"Warning : filter size is too small for the time series length, got {self.filter_size} for a time series of length {len_TS}. Setting filter size to 2.")

        self.increasing_filter = np.concatenate([-1*np.ones(self.filter_size//2), np.ones(self.filter_size//2)])
        self.decreasing_filter = np.concatenate([np.ones(self.filter_size//2), -1*np.ones(self.filter_size//2)])
        self.peak_filter = self.gaussian_second_derivative(self.filter_size)[1]

    def gaussian_second_derivative(self, n, xmin=-1, xmax=1):  #voir ici s'il faut scale xmin et xmax, idk
        x = np.linspace(xmin, xmax, n)
        phi = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
        phi_dd = (x**2 - 1) * phi
        return x, phi_dd
    
def Filters_representation_aggregation(x, repr = '2_val', filter_size=None):
    '''
    x : Time serie input data
    repr : '2_val' or 'mean'
    2_val : represent each segment by its first and last value
    mean : represent each segment by its mean value
    Returns the reduced time serie
    '''

    n = len(x)
    trend_filters = Trend_filters(n, filter_size=filter_size)
    X = []

    inc = np.convolve(x, trend_filters.increasing_filter, mode='same')
    dec = np.convolve(x, trend_filters.decreasing_filter, mode='same')
    peak = np.convolve(x, trend_filters.peak_filter, mode='same')

    for i in range(n):
        if inc[i] > 0:
            X_add = [x[i]]
            for j in range(i, n):
                if inc[j] > 0:
                    X_add.append(x[j])
                #else:
                #    i = j
            if repr == '2_val':
                X.extend([X_add[0],X_add[-1]])
            elif repr == 'mean':
                X.extend([np.mean(X_add)])
                    
        if dec[i] > 0:
            X_add = [x[i]]
            for j in range(i, n):
                if dec[j] > 0:
                    X_add.append(x[j])
                #else:
                #    i = j
            if repr == '2_val':
                X.extend([X_add[0],X_add[-1]])
            elif repr == 'mean':
                X.extend([np.mean(X_add)])

        if peak[i] > 0:
            X_add = [x[i]]
            for j in range(i, n):
                if peak[j] > 0:
                    X_add.append(x[j])
                #else:
                #    i = j
            if repr == '2_val':
                X.extend([X_add[0],X_add[-1]])
            elif repr == 'mean':
                X.extend([np.mean(X_add)])
    
    if repr == 'mean':
        X = np.array(X).round(2)
        
    return X


def _resize_1d(series, target_length, mode='pad', pad_value=0.0):
    """Resize a 1D sequence to target_length with padding or truncation."""
    arr = np.asarray(series, dtype=float).reshape(-1)

    if target_length <= 0:
        raise ValueError("target_length must be > 0")

    if arr.size == 0:
        arr = np.array([pad_value], dtype=float)

    if arr.size == target_length:
        return arr

    if arr.size > target_length:
        if mode == 'truncate':
            return arr[:target_length]
        return arr[:target_length]

    pad_len = target_length - arr.size
    return np.concatenate([arr, np.full(pad_len, pad_value, dtype=float)])


def FRA_reduce_batch(X, repr='mean', filter_size=None, output_length=None, mode='pad', pad_value=0.0):
    """
    Apply FRA on a 4D batch and return a fixed-size tensor.

    Parameters
    ----------
    X : np.ndarray or torch.Tensor
        Shape (n_series, n_windows, n_channels, window_size)
    repr : str
        FRA representation mode, 'mean' or '2_val'.
    filter_size : int or None
        Optional filter size used by Trend_filters.
    output_length : int or None
        Final length for each reduced series. If None, uses input window_size.
    mode : str
        'pad' or 'truncate'. Both keep fixed output_length.
    pad_value : float
        Value used for padding.
    """
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()

    if X.ndim != 4:
        raise ValueError("X must be 4D with shape (n_series, n_windows, n_channels, window_size)")

    n_series, n_windows, n_channels, window_size = X.shape
    target_length = window_size if output_length is None else int(output_length)

    X_reduced = np.zeros((n_series, n_windows, n_channels, target_length), dtype=float)

    for i in range(n_series):
        for w in range(n_windows):
            for c in range(n_channels):
                reduced = Filters_representation_aggregation(X[i, w, c, :], repr=repr, filter_size=filter_size)
                if isinstance(reduced, list):
                    reduced = np.array(reduced, dtype=float)

                if reduced.size == 0:
                    fallback = float(np.mean(X[i, w, c, :]))
                    reduced = np.array([fallback], dtype=float)

                X_reduced[i, w, c, :] = _resize_1d(reduced, target_length, mode=mode, pad_value=pad_value)

    return torch.from_numpy(X_reduced).float()

def Speed_aggregation_reduction(x, repr = '2_val'):
    '''
    x : Time serie input data
    repr : '2_val' or 'mean'
    2_val : represent each segment by its first and last value
    mean : represent each segment by its mean value
    Returns the reduced time serie
    '''

    n = len(x)
    X = []

    speed = np.array([x[i+1]-x[i] for i in range(n-1)])

    for i in range(n-1):
        if speed[i] > 0:
            X_add = [x[i]]
            for j in range(i, n-1):
                if speed[j] > 0:
                    X_add.append(x[j])
                else:
                    i = j
            if repr == '2_val':
                X.extend([X_add[0],X_add[-1]])
            elif repr == 'mean':
                X.extend([np.mean(X_add)])
                    

        if speed[i] < 0:
            X_add = [x[i]]
            for j in range(i, n-1):
                if speed[j] < 0:
                    X_add.append(x[j])
                else:
                    i = j
            if repr == '2_val':
                X.extend([X_add[0],X_add[-1]])
            elif repr == 'mean':
                X.extend([np.mean(X_add)])

        if i>0:
            if speed[i]*speed[i-1] < 0:
                X_add = [x[i]]
    
    if repr == 'mean':
        X = np.array(X).round(2)
        
    return X

if __name__ == "__main__":
    data = [1, 2, 300, 2, 1, 5, 4]*3+[0]*100
    '''
    r = Filters_representation_aggregation(data, repr='mean')
    print(r)

    r1 = Filters_representation_aggregation(data, repr='2_val')

    r2 = Speed_aggregation_reduction(data, repr='2_val')

    r3 = Speed_aggregation_reduction(data, repr='mean')

    plt.figure(figsize=(12, 6)) 
    plt.title('Comparaisons des représentations par filtres et excates')
    plt.clf()
    plt.subplot(2,2,1)    
    plt.plot(data, label='Original Time Series')
    plt.plot(r, label=f'Filters reduced Time Series (mean) of length {len(r)}', linestyle='--')

    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()

    plt.subplot(2,2,2)
    plt.plot(data, label='Original Time Series')
    plt.plot(r1, label=f'Filters reduced Time Series (2_val) of length {len(r1)}', linestyle=':')

    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()

    plt.subplot(2,2,3)
    plt.plot(data, label='Original Time Series')
    plt.plot(r2, label=f'Speed Reduction (2_val) of length {len(r2)}', linestyle='-.')

    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()

    plt.subplot(2,2,4)
    plt.plot(data, label='Original Time Series')
    plt.plot(r3, label=f'Speed Reduction (mean) of length {len(r3)}', linestyle='-')

    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()

    plt.show()
    '''