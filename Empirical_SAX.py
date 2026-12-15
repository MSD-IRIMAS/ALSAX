import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from math import inf
import torch
from packages.utils import znormalisation, encode_labels
from aeon.datasets import load_classification
from torch.utils.data import Subset
from reduction_calculation import PAA, Trend_filters, Filters_representation_aggregation , PAA_aeon, FRA_reduce_batch
from test_SAX import SAX_perso , SAX_aeon


class ECDF:
    '''
    dataset: if True, process a dataset of time series; if False, process a single time series
    '''
    def __init__(self, dataset,alphabet_size=10, reduction = 'None'):
        if isinstance(dataset, torch.Tensor):
            dataset = dataset.detach().cpu().numpy()

        self.values = dataset.flatten()
        self.ecdf = sm.distributions.ECDF(self.values)

        a = alphabet_size    
        
        self.u_vals = np.linspace(1/a,1,a)     

        self.breakpoints = np.concatenate([[-inf],np.quantile(self.values, self.u_vals, method = 'lower')])

    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return self.ecdf(x) 
    

class ALSAX:   
    ''' 
    Creates empirical cumulative distribution function based on the given dataset and calculates the related breakpoints
    dataset: if True, process a dataset of time series; if False, process a single time series
    '''
    def __init__(self, Dataset,alphabet_size=10):
        #self.ecdf = ECDF(Dataset,alphabet_size)
        ecdf = ECDF(Dataset,alphabet_size)
        self.breakpoints = ecdf.breakpoints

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
    

def curve_breakpoints(breakpoints,dilatation = 1):
    a = len(breakpoints)
    return [dilatation/(a*(breakpoints[i+1]-breakpoints[i])) for i in range(len(breakpoints)-1)]

def windowing_representation(Dataset,stride,alphabet_size,window_size=None,representation = ALSAX,data_type = 'numpy',reduction = 'None',n_segments = 4,batch_size=None,threshold=0.1):

    if representation == SAX_aeon: #SAX aeon contient déjà PAA
        reduction = None

    x_train, y_train = load_classification(Dataset,split='train') 
    x_test, y_test = load_classification(Dataset,split='test') 

    x_train = np.squeeze(x_train)
    y_train = np.squeeze(y_train)
    x_test = np.squeeze(x_test)
    y_test = np.squeeze(y_test)


    # print(x_train.shape)

    x_train = np.expand_dims(x_train, axis=2)
    x_test = np.expand_dims(x_test, axis=2)

    y_train = encode_labels(y_train)
    y_test = encode_labels(y_test)

    length_TS = int(x_train.shape[1])

    if window_size is None:
        window_size = int(0.3*length_TS)    

    labels = np.unique(y_train)
    
    X_train = torch.from_numpy(x_train).float().unfold(1,window_size,stride)
    x_test = torch.from_numpy(x_test).unfold(1,window_size,stride)   #obligé de le faire là sinon le paa réduit trop la dimension

    # print(X_train.shape)
    # print(x_train.shape)

    X_train = X_train.permute(0, 3, 2, 1).numpy()
    x_test = x_test.permute(0, 3, 2, 1).numpy()

    X_train = torch.from_numpy(znormalisation(X_train,threshold=threshold))
    x_test = torch.from_numpy(znormalisation(x_test,threshold=threshold))

    X_train = X_train.permute(0, 3, 2, 1)
    x_test = x_test.permute(0, 3, 2, 1)

    # print(f'X_train = {X_train}')

    if reduction != 'None' and representation != SAX_aeon:   #PAA intégré dans SAX aeon
        if reduction == 'PAA_aeon':
            paa = PAA_aeon(n_segments)
            X_train = paa.fit_transform(X_train)
            x_test = paa.fit_transform(x_test)

        elif reduction == 'PAA':
            paa = PAA(n_segments)
            X_train = paa.fit_transform(X_train)
            x_test = paa.fit_transform(x_test)

        elif reduction == 'FRA':
            # FRA produces variable-length outputs; enforce a fixed window size with padding/truncation.
            X_train = FRA_reduce_batch(
                X_train,
                repr='mean',
                filter_size=None,
                output_length=X_train.shape[-1],
                mode='pad',
                pad_value=0.0,
            )
            x_test = FRA_reduce_batch(
                x_test,
                repr='mean',
                filter_size=None,
                output_length=x_test.shape[-1],
                mode='pad',
                pad_value=0.0,
            )

    # print(X_train.shape)
    n_train_series, n_train_windows, train_channels, train_win_size = X_train.shape

 #on rempile les windows comme de nouvelles TS

    y_train_win = torch.tensor([[y_train[i]]*n_train_windows for i in range(len(y_train))], dtype=torch.long).flatten().reshape(-1,1)
    #print(y_train_win.shape)

    #-------------------passage en représentation ALSAX-------------------------
    S = []

    X_train_representation = []

    if representation != SAX_aeon:
        for i in range(n_train_windows):
            s = representation(X_train[:,i,:,:],alphabet_size=alphabet_size)
            S.append(s)

            X_train_representation.append(s.symbolic_representation(X_train[:,i,:,:]))


    # print(f'S={S}')

    if representation == SAX_aeon:
        # SAX_aeon doit aussi être appliquée par fenêtre, pas globalement
        for i in range(n_train_windows):
            s = representation(n_segments, alphabet_size=alphabet_size)
            S.append(s)
            X_train_representation.append(s.symbolic_representation(X_train[:,i,:,:].cpu().numpy()))
        # print(X_train.shape)

    #-------------------------------------------------------------------------

    X_train = X_train.contiguous().view(n_train_series * n_train_windows,train_channels,train_win_size).cpu().numpy()
    X_train_representation = np.concatenate(X_train_representation, axis=0)
    # print(f'X_train = {X_train}')

    # print(f'X_train.shape = {X_train.shape}')



    # print(f'X_train_representation shape: {X_train_representation.shape}')
    # print(f'X_test_representation shape: {X_test_representation.shape}')

    # print(f'X_train shape: {X_train.shape}')
    # print(f'X_test shape: {X_test.shape}')

    if data_type == 'numpy':
        return X_train, X_train_representation,  x_test ,  S , labels , y_train_win.cpu().numpy(), y_test

    raise ValueError(f"Unsupported data_type='{data_type}'. Use 'numpy'.")
    
    # elif data_type == 'dataloader':

    #     train_dataset_representation = torch.utils.data.TensorDataset(torch.from_numpy(X_train_representation).float(), y_train_win)
    #     train_loader_representation = [torch.utils.data.DataLoader(dataset=Subset(train_dataset_representation,range(i*n_train_windows, (i+1)*n_train_windows)),batch_size=batch_size,shuffle=False)for i in range(len(train_dataset_representation)//n_train_windows)]

    #     test_dataset_representation = torch.utils.data.TensorDataset(torch.from_numpy(x_test).float(),torch.tensor(y_test.flatten(),dtype = torch.long))
    #     test_loader_representation = [torch.utils.data.DataLoader(dataset=Subset(test_dataset_representation,range(i*n_test_windows, (i+1)*n_test_windows)),batch_size=batch_size,shuffle=False)for i in range(len(test_dataset_representation)//n_test_windows)]

    #     train_dataset = torch.utils.data.TensorDataset(torch.from_numpy(X_train).float(), torch.tensor(y_train_win.flatten(), dtype=torch.long))
    #     train_loader = [torch.utils.data.DataLoader(dataset=Subset(train_dataset,range(i*n_train_windows, (i+1)*n_train_windows)),batch_size=batch_size,shuffle=False)for i in range(len(train_dataset)//n_train_windows)]

    #     test_dataset = torch.utils.data.TensorDataset(torch.from_numpy(X_test).float(), torch.tensor(y_test_win.flatten(), dtype=torch.long))
    #     test_loader = [torch.utils.data.DataLoader(dataset=Subset(test_dataset,range(i*n_test_windows, (i+1)*n_test_windows)),batch_size=batch_size,shuffle=False)for i in range(len(test_dataset)//n_test_windows)]

    #     if data_type == 'dataloader':
    #         return train_loader, train_loader_representation, test_loader, test_loader_representation, S, labels
        

if __name__ == "__main__":
    batch_size = 10000000

    Dataset = 'Coffee'
    #file_path_portable = "../data/UCRarchive/"

    window_size = 100   #On va calculer l'Empirical CDF sur des fenêtres du dataset de taille window_size
    stride = 1          #On fait glisser la fenêtre d'un pas de taille stride à chaque étape
    alphabet_size = 10

    #print(x_train.shape)

    X_train, X_train_representation,  x_test ,  S , labels , y_train_win, y_test= windowing_representation(Dataset, 
                                                                                                    window_size=window_size,
                                                                                                    batch_size=batch_size, 
                                                                                                    stride=stride, 
                                                                                                    alphabet_size = alphabet_size,representation=ALSAX,data_type='numpy')
    
    X_train1, X_train_representation1,  x_test1 ,  S1 , labels1 , y_train_win1, y_test1= windowing_representation(Dataset,
                                                                                                    window_size=window_size, 
                                                                                                    batch_size=batch_size, 
                                                                                                    stride=stride, 
                                                                                                    alphabet_size = alphabet_size,representation=SAX_perso,data_type='numpy')

    X_batch, y_batch =  X_train  , y_train_win            #next(iter(train_loader[0]))   #L'indice des loader identifie la série d'origine qu'on a ensuite fenêtrée, le second indice 
    ALSax_x_batch , ALSax_y_batch =  X_train1   , y_train_win1    #next(iter(train_loader_ALSAX[0]))     #identifie la fenêtre
    SAX_x_batch , SAX_y_batch =  x_test1 , y_test1     #next(iter(train_loader_SAX[0]))     #identifie la fenêtre

    #les indices de train_loader et train_loader_représentation ne sont plus alignés: à corriger si besoin s'en fait

    # print(f'Sax_x_batch.shape: {Sax_x_batch.shape}')
    # print(f'Sax_y_batch.shape: {Sax_y_batch.shape}')

    # print(f'X_batch.shape: {X_batch.shape}')
    # print(Sax_x_batch.shape)

    plt.figure()
    plt.clf()

    saut = 5
    n_print = window_size//saut

    for i in range(n_print):    #On affiche un élément et l'évolution de sa représentation ALSAX sur chacune des fenêtres
        plt.subplot(1,2,1)
        x = X_batch[i*saut] 
        time = np.linspace(i*saut+1, i*saut+x.shape[1], x.shape[1])
        xx = S1[i*saut].symbolic_representation(x)
        xxx = S[i*saut].symbolic_representation(x)
        # print(x.shape,xx.shape,xxx.shape,time.shape)
        Curve_breakpoints = curve_breakpoints(S[i*saut].breakpoints)
        Curve_breakpoints1 = curve_breakpoints(S1[i*saut].breakpoints)

        plt.plot(time, x.flatten(), label=f"Original time serie",lw=4)
        plt.plot(time, xx.flatten(),label=f"SAX representation",lw=1)
        plt.plot(time, xxx.flatten(), label=f"ALSAX representation",lw=1)
        plt.legend()
        plt.title(f"ALSAX vs original time series on {Dataset}")
        plt.xlabel("Time step")
        plt.ylabel("Value")

        B = S[i*saut].breakpoints
        B1 = S1[i*saut].breakpoints
        # print(len(B1), len(B))
        for j in range(len(S[i*saut].breakpoints)):
            plt.plot(time, [B[j]]*x.shape[1] , '--', color='gray', lw=1)
            plt.plot(time, [B1[j]]*x.shape[1] , '--', color='magenta', lw=1)

        plt.subplot(1,2,2)
        plt.step(S[i*saut].breakpoints[1:],Curve_breakpoints, 'gray', label=f"Breakpoints ALSAX {i*saut}",where='post')
        plt.step(S1[i*saut].breakpoints[1:],Curve_breakpoints1, 'magenta', label=f"Breakpoints SAX {i*saut}",where='post')

        plt.legend()
        plt.title(f"Breakpoints density approximation on {Dataset}")
        plt.xlabel("Breakpoint values")
        plt.ylabel("Density approximation")
        plt.show()

