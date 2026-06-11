from scipy.stats import norm
from math import inf
import numpy as np
from aeon.transformations.collection.dictionary_based import SAX

class SAX_aeon():
    def __init__(self, n_segments, alphabet_size):
        self.n_segments = n_segments
        self.alphabet_size = alphabet_size
        self.sax = SAX(n_segments=n_segments, alphabet_size=alphabet_size)
    
    def symbolic_representation(self, X):
        if not isinstance(X, np.ndarray):
            X = X.numpy()
        return self.sax.fit_transform(X)


class SAX_perso():
    '''
    Calculates breakpoints for Gaussian distribution and provides symbolic representation
    dataset just permits to match arguments for ALSAX
    '''
    def __init__(self,dataset,alphabet_size=10):
        self.breakpoints = self.quantiles(alphabet_size)

    def quantiles(self,alphabet_size):   #Ici c'est simple puisque les breakpoints ne vont pas dépendre de la window
        breakpoints = [ -inf ]
        for i in range(1, alphabet_size+1):
            breakpoints.append(norm.ppf(i / alphabet_size, 0, 1))
        return breakpoints

    def symbolic_representation(self, x):
        breakpoints = np.array(self.breakpoints)
        if not isinstance(x, np.ndarray):
            x = x.detach().cpu().numpy()
        res = x.copy()
        for i in breakpoints:
            res[x >i ] = i 
        return res
    
    def symbolic_representation_closest(self, x):
        breakpoints = np.array(self.breakpoints)
        if not isinstance(x, np.ndarray):
            x = x.detach().cpu().numpy()
        res = x.copy()
        distances = np.abs(res[..., np.newaxis] - breakpoints)  
        indices = np.argmin(distances, axis=-1)
        res = breakpoints[indices]
        return res

'''
    
if __name__ == "__main__":
    batch_size = 5

    Dataset = 'Coffee'

    x_train, y_train , x_test , y_test = load_data(Dataset,file_path_portable)

    x_train = znormalisation(x_train)
    x_test = znormalisation(x_test)

    x_train = np.expand_dims(x_train, axis=2)
    x_test = np.expand_dims(x_test, axis=2)

    y_train = encode_labels(y_train)
    y_test = encode_labels(y_test)

    length_TS = int(x_train.shape[1])
    n_classes = len(np.unique(y_train))

    window_size = 100   #On va calculer l'empirical ECDF sur des fenêtres du dataset de taille window_size
    stride = 1          #On fait glisser la fenêtre d'un pas de taille stride à chaque étape

    #print(x_train.shape)

    X_train = torch.tensor(x_train, dtype=torch.float32).unfold(1,window_size,stride)

    n_series, n_windows, channels, win_size = X_train.shape

    X_train = X_train.contiguous().view(n_series * n_windows,channels,win_size)  #on rempile les windows comme de nouvelles TS

    y_train_win = torch.tensor([[y_train[i]]*n_windows for i in range(len(y_train))], dtype=torch.long).flatten()

    X_test = torch.tensor(x_test, dtype=torch.float32).unfold(1, window_size, stride)
    n_series, n_windows, channels, win_size = X_test.shape

    X_test = X_test.contiguous().view(n_series * n_windows,channels,win_size)  #on rempile les windows comme de nouvelles TS

    y_test_win = torch.tensor([[y_test[i]]*n_windows for i in range(len(y_test))], dtype=torch.long).flatten()

    # #-------------------passage en représentation SAX-------------------------

    S = SAX_perso(x_train,alphabet_size=10)

    # #print(f'S.breakpoints = {S.breakpoints}')

    # train_dataset_SAX = S.symbolic_representation(X_train)
    # test_dataset_SAX = S.symbolic_representation(X_test)

    # #-------------------------------------------------------------------------

    train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train_win, dtype=torch.long))
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=False)


    test_dataset = torch.utils.data.TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test_win, dtype=torch.long))
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)


    # train_dataset_SAX = torch.utils.data.TensorDataset(torch.tensor(train_dataset_SAX, dtype=torch.float32), torch.tensor(y_train_win, dtype=torch.long))
    # train_loader_SAX = torch.utils.data.DataLoader(dataset=train_dataset_SAX, batch_size=batch_size, shuffle=True)


    # test_dataset_SAX = torch.utils.data.TensorDataset(torch.tensor(test_dataset_SAX, dtype=torch.float32), torch.tensor(y_test_win, dtype=torch.long))
    # test_loader_SAX = torch.utils.data.DataLoader(dataset=test_dataset_SAX, batch_size=batch_size, shuffle=True)

    X_batch, y_batch = next(iter(train_loader))
    # Sax_x_batch, Sax_y_batch = next(iter(train_loader_SAX))

    time = np.linspace(0, window_size-1, window_size)

    plt.figure()
    plt.clf()
    for i in range(1):
        x = X_batch[i].cpu().numpy()
        xx = S.symbolic_representation(X_batch)[i]   
        xxx = S.symbolic_representation_closest(X_batch)[i]
        plt.plot(time, x.flatten(), 'b', label="Original time series")
        plt.plot(time, xx.flatten(), 'g', label="SAX representation")
        plt.plot(time, xxx.flatten(), 'ro-', label="SAX closest representation")


        for i in range(len(S.breakpoints)):
            plt.plot(time, [S.breakpoints[i]]*window_size, '--', color='gray', lw=1)

    plt.legend()
    plt.title(f"SAX vs original time series on {Dataset}")
    plt.xlabel("Time step")
    plt.ylabel("Value")
    plt.show()
'''