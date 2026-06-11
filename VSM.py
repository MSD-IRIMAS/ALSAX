from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from test_SAX import SAX_perso , SAX_aeon
from Empirical_SAX import ALSAX , curve_breakpoints, windowing_representation
import matplotlib.pyplot as plt
import torch 
import sys
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import pandas as pd


#On construit les "bag of patterns" pour chaque classe d'un dataset 
#puis on va éliminer les patterns redondants entre les classes
#et on va mesurer la fréquence de chaque pattern sur le dataset donné.
#On appliquera le windowing avant pour avoir une méthode qui fonctionne
#sur un dataset en général 
# def count_occurence(X, y):
#     full_array = np.c_[X, y.reshape(-1, 1, 1)]
#     unique_patterns, counts = np.unique(full_array, axis=0, return_counts=True)
#     return unique_patterns, counts

# def count_occurence_per_class(X, y, interest_class):
#     vectors = X[y.flatten() == interest_class]
#     unique_patterns, counts = np.unique(vectors, axis=0, return_counts=True)
#     return unique_patterns, counts/ len(vectors)  #normalisation par le nombre de patterns dans la classe

class BOP:
    '''
    dataset : a dataset of time series on which windowing and representation HAVE BEEN APPLIED
    Basis_size : number of patterns to keep for the classification base (the N most frequent patterns in each class)
    size_of_patterns : size of patterns in the bag
    '''
    def __init__(self, windowed_representation , Basis_size = 100,size_of_patterns = None):   
        w = windowed_representation
        self.Basis_size = Basis_size  #le nombre de patterns retenus pour la base de classification
        self.dataset_train = w[1]  #le dataset sous forme de représentations
        # print(f'self.dataset_train= {self.dataset_train}')
        self.representation_windowed = w[3]  #Les différentes fonctions pour représenter les fenêtres (SAX, ALSAX, etc.)
        # print(f'self.dataset_train shape = {self.dataset_train.shape} and self.representation_windowed= {self.representation_windowed}')
        self.labels = w[-2]  #les labels des séries fenêtrées
        n_TS = self.dataset_train.shape[0] 
        self.window_size = self.dataset_train.shape[-1]

        if size_of_patterns is not None:
            self.size_of_patterns = size_of_patterns
        else:
            self.size_of_patterns = int(0.4*self.window_size)

        self.words_on_train , self.words_labels = self.words_dataset()
        self.classes = np.unique(self.words_labels)
        # print(f'self.words_on_train = {self.words_on_train}')

        self._resolve_basis_size()

        self.bag_of_patterns , self.pattern_frequencies = self.build_BOP()
        # print(f'self.bag_of_patterns = {self.bag_of_patterns}')
        # print(f'bag_of_patterns shape = {self.bag_of_patterns.shape} and pattern_frequencies shape = {self.pattern_frequencies.shape}')

    def _resolve_basis_size(self):
        unique_counts = []
        for c in self.classes:
            vectors = self.words_on_train[self.words_labels.flatten() == c]
            unique_patterns = np.unique(vectors, axis=0)
            unique_counts.append(len(unique_patterns))

        min_unique_patterns = min(unique_counts)

        if self.Basis_size is None:
            basis = min_unique_patterns // 10
            if basis == 0:
                basis = min_unique_patterns
            self.Basis_size = basis
            print(f'Setting basis size to {self.Basis_size}.')
        elif self.Basis_size > min_unique_patterns:
            print(
                f'Warning: requested basis size ({self.Basis_size}) is larger than the smallest '
                f'class dictionary ({min_unique_patterns}). Using {min_unique_patterns}.'
            )
            self.Basis_size = min_unique_patterns

    def count_occurence_per_class(self,X, y, interest_class):
        vectors = X[y.flatten() == interest_class]
        unique_patterns, counts = np.unique(vectors, axis=0, return_counts=True)
        print(f'Class {interest_class} has {len(vectors)} patterns and {len(unique_patterns)} unique patterns')

        # Retourne les N patterns les plus fréquents
        sorted_indices = np.argsort(counts)[::-1][:self.Basis_size]

        unique_patterns_frequency = np.concatenate([unique_patterns[sorted_indices],
                                                    np.broadcast_to(counts[sorted_indices][:, None, None]/len(vectors), 
                                                    (self.Basis_size, unique_patterns.shape[1], 1))],
                                                    axis=2)
        #J'ai rajouté la fréquence à la fin du pattern pour que ce soit plus pratique à gérer dans VSM

        # print(f'unique_patterns_frequency[1]={unique_patterns_frequency[1]} and unique_patterns[sorted_indices][1],counts[sorted_indices][1]={unique_patterns[sorted_indices][1]},{counts[sorted_indices][1]/len(vectors)}')

        return unique_patterns_frequency
    
    def words_dataset(self):
        X = self.dataset_train
        lab = self.labels
        # print(X.shape)
        # print(lab.shape)
        # print(X)

        words = np.array([X[:,:,i:i+self.size_of_patterns] for i in range(self.window_size-self.size_of_patterns+1)])
        lab = np.array([[lab[i]]*(self.window_size-self.size_of_patterns+1) for i in range(len(lab))])
        # print(f'words={words}')
        # print(lab.shape)

        words = np.concatenate(words, axis=0)
        lab = np.concatenate(lab, axis=0)
        # print(words.shape)
        # print(lab.shape)

        # print(f'True label = {self.labels[10:20]} and dilated label = {lab[10*(X.shape[2]-self.size_of_patterns+1):20*(X.shape[2]-self.size_of_patterns+1)]}')

        return words , lab

        
    def build_BOP(self):
        bag_of_patterns = []

        for i in self.classes:
            bag_of_patterns.append(self.count_occurence_per_class(self.words_on_train, self.words_labels, i))

        bag_of_patterns = np.array(bag_of_patterns)

        # print(bag_of_patterns.shape)

        pattern_frequencies = np.array(bag_of_patterns[:,:,:,-1],dtype = float)
        # print(f'pattern_frequencies.shape = {pattern_frequencies.shape}')

        return bag_of_patterns , pattern_frequencies
        




#VSM va prendre une matrice de patterns avec les fréquences par classe
#et minimiser la distance cosinus entre les patterns de la série à
#classifier et les patterns de chaque classe
class VSM:
    '''
    windowed_representation : formatage d'un dataset de l'UCR avec windowing et représentation appliqués
    Basis_size : dimension de la base de classification
    td_idf : si on veut appliquer le TF-IDF sur les fréquences des patterns
    size_of_patterns : taille des patterns dans le bag of patterns
    TS : la série temporelle à classifier
    '''
    def __init__(self,windowed_representation, Basis_size = None,tf_idf = False,size_of_patterns = None):
        self.BOP = BOP(windowed_representation, Basis_size,size_of_patterns)
        self.Basis_size = self.BOP.Basis_size
        # print(self.BOP.bag_of_patterns)
        self.bag_of_patterns , self.pattern_frequencies = self.BOP.bag_of_patterns, self.BOP.pattern_frequencies
        # print(f'self.bag_of_patterns shape = {self.bag_of_patterns.shape} and self.pattern_frequencies shape = {self.pattern_frequencies.shape}')
        # print(f'Redundancy calc = {[cosine_similarity(self.pattern_frequencies[i,:].reshape(1, -1), self.pattern_frequencies[j,:].reshape(1, -1))[0, 0] for i in range(len(self.BOP.classes)) for j in range(i+1, len(self.BOP.classes))]}')
        # print(f'bag_of_patterns shape = {self.bag_of_patterns.shape} and pattern_frequencies shape = {self.pattern_frequencies.shape}')
        self.representation_windowed = self.BOP.representation_windowed
        self.window_size = self.BOP.window_size
        self.size_of_patterns = self.BOP.size_of_patterns  #Repasser size_of_patterns en argument si besoin
        self.n_windows = len(self.representation_windowed)
        if tf_idf:
            for i in range(self.pattern_frequencies.shape[0]):   #numéro de la classe
                for j in range(self.pattern_frequencies.shape[1]):  #numéro du pattern dans la classe
                    # print(f'self.idf(i,j) = {self.idf(i,j)} and self.tf(i,j) = {self.tf(i,j)}')
                    self.pattern_frequencies[i,j] = self.tf(i,j)*self.idf(i,j)  #pattern_frequencies devrai être renommé pattern_weights je pense
                    # print(f'After TF-IDF, pattern_frequencies[{i},{j}] = {self.pattern_frequencies[i,j]}')
        # print(f'Final pattern frequencies (or weights) after TF-IDF if applied: {self.pattern_frequencies}')
        # print(f'self.bag_of_patterns = {self.bag_of_patterns}')

    def tf(self,t,d):
        f_td = float(np.mean(self.bag_of_patterns[t,d,:,-1]))  #la fréquence du pattern d de la classe t
        return np.log(1+f_td)  
        # if f_td > 0:
        #     return np.log(1+f_td)
        # else:
        #     return 0
        
    def idf(self,D,d):   #problème: retourne 0 en permanence
        N = len(self.BOP.classes) 
        # print(f'N = {N}')
        pattern = self.bag_of_patterns[D,d,:,:-1]
        # print(f'self.bag_of_patterns = {self.bag_of_patterns}')
        # print(f'pattern = {pattern}')
        df_t = 0 #le nombre de classes contenant le pattern numéro d de la classe D
        for classe in range(N):
            for ref in range(self.Basis_size):
                # print(f'self.bag_of_patterns[classe,ref,0,:-1] = {self.bag_of_patterns[classe,ref,0,:-1]}')
                if np.array_equal(self.bag_of_patterns[classe,ref,:,:-1], pattern):
                    df_t +=1
                    break
        # print(df_t)
        # print(f'np.log(N/df_t) = {np.log(N/df_t)}')
        return np.log(N/df_t)   #le nombre de classes divisé par le nombre de classes contenant le pattern d



    def classify(self, TS):
        # print(f'TS_windowed shape = {TS.shape}')
        if isinstance(TS, torch.Tensor):
            TS = TS.detach().cpu().numpy()

        window_representations = []
        for i in range(self.n_windows):
            window = TS[i]

            # SAX_aeon expects a collection-like shape: (n_cases, n_channels, n_timepoints)
            if isinstance(window, np.ndarray):
                if window.ndim == 1:
                    window = window[np.newaxis, np.newaxis, :]
                elif window.ndim == 2:
                    window = window[np.newaxis, :, :]

            rep = self.representation_windowed[i].symbolic_representation(window)
            rep = np.asarray(rep)
            if rep.ndim == 2:
                rep = rep[np.newaxis, :, :]

            window_representations.append(rep)

        TS_windowed_representation = np.concatenate(window_representations, axis=0)
        # print(f'TS_windowed_representation shape = {TS_windowed_representation.shape}')
        bag_of_patterns = self.bag_of_patterns[:,:,:,:-1]  #on prend que les patterns sans les fréquences pour faire le matching
        # print(f'bag_of_patterns = {bag_of_patterns}')
        effective_window_size = TS_windowed_representation.shape[-1]
        if self.size_of_patterns > effective_window_size:
            raise ValueError(
                f"size_of_patterns ({self.size_of_patterns}) > effective window size ({effective_window_size})"
            )

        TS_patterns = np.concatenate(
            [TS_windowed_representation[:, :, i:i + self.size_of_patterns]
             for i in range(effective_window_size - self.size_of_patterns + 1)],
            axis=0,
        )
        # print(f'TS_patterns shape = {TS_patterns.shape}')
        TS_base_match_frequency = np.zeros((len(self.BOP.classes), self.BOP.Basis_size)) 
        n_classes , n_patterns , dimension, pattern_size = bag_of_patterns.shape
        score = np.zeros(n_classes)
        for classe in range(n_classes):
            for j in range(self.BOP.Basis_size):  
                # print(j)
                # print(bag_of_patterns.shape)
                pattern = bag_of_patterns[classe,j,:,:]
                # print(pattern)
                # print(f'patterns shape = {patterns.shape}')
                matches = np.all(TS_patterns == pattern, axis=(1, 2))
                # print(matches)
                TS_base_match_frequency[classe,j] += matches.sum()/TS_patterns.shape[0] 
            # print(f'TS_base_match_frequency for class {classe} = {TS_base_match_frequency[classe,:]} and pattern_frequencies for class {classe} = {self.pattern_frequencies[classe,:]}')
            score[classe] = cosine_similarity(TS_base_match_frequency[classe,:].reshape(1, -1), self.pattern_frequencies[classe,:].reshape(1, -1))[0,0]
        # print(np.argmax(score))
        # print(score)

        return np.argmax(score)
    

if __name__ == "__main__":

    Dataset = 'SyntheticControl'  


    window_size = 42   #On prend les valeurs optimale du papier SAX-VSM  
    alphabet_size = 4
    n_segments = 8      #size_of_patterns<n_segments<window_size
                        #il faut len(TS)>window_size>size_of_patterns pour que ça marche
                        #En auto, on va choisir window_size=30% len(TS) et size_of_patterns = 40% window_size 
                        

    stride = 1
    Basis_size = None
    tf_idf = True
    size_of_patterns = 5
    reduction = 'FRA'  #None, 'PAA', 'FRA' (Filters Representation Aggregation)
    threshold = 0  #seuil de redondance pour éliminer les patterns trop similaires entre les classes

    representation = ALSAX

    representation2 = SAX_perso

    w = windowing_representation(Dataset,stride,alphabet_size,window_size=window_size,representation = representation,data_type = 'numpy',reduction = reduction, n_segments = n_segments,batch_size=None,threshold=threshold)                                

    w1 = windowing_representation(Dataset,stride,alphabet_size,window_size=window_size,representation = representation2,data_type = 'numpy',reduction = reduction, n_segments = n_segments,batch_size=None,threshold=threshold)

    classifier = VSM(w , Basis_size=Basis_size,tf_idf=tf_idf,size_of_patterns=size_of_patterns)

    classifier2 = VSM(w1 , Basis_size=Basis_size,tf_idf=tf_idf,size_of_patterns=size_of_patterns)

    # print(f'classifier.pattern_frequencies = {classifier.pattern_frequencies[0]}'  )
    # print(f'classifier2.pattern_frequencies = {classifier.pattern_frequencies[1]}'  )
    # print(f'classifier.breakpoints = {w[3].breakpoints}'  )
    # print(f'classifier2.breakpoints = {w1[3].breakpoints}')

    test_dataset = w[2]
    labels = w[-1]

    #print(test_dataset.shape)
    '''
    acc = 0
    acc1 = 0
    n = len(test_dataset) 

    for i in range(n):
        # print(f'classifier.classify(i) = {classifier.classify(test_dataset[i])} and true label = {labels[i]}')
        acc += (classifier.classify(test_dataset[i]) == labels[i])
        acc1 += (classifier2.classify(test_dataset[i]) == labels[i])

        sys.stdout.write(
            f"\rAccuracy ALSAX-VSM = {acc/i:.4f}% | Accuracy SAX-VSM = {acc1/i:.4f}% |advancement : {i/n*100:.2f}%"
        )
        sys.stdout.flush()

    print(f'\nFinal Accuracy ALSAX-VSM = {acc/n:.4f}% | Final Accuracy SAX-VSM = {acc1/n:.4f}%')
    '''
    

    y_true = []
    y_pred_alsax = []
    y_pred_sax = []

    n = len(test_dataset)

    for i in range(n):

        pred1 = classifier.classify(test_dataset[i])
        pred2 = classifier2.classify(test_dataset[i])
        true  = labels[i]

        y_true.append(true)
        y_pred_alsax.append(pred1)
        y_pred_sax.append(pred2)

        acc  = accuracy_score(y_true, y_pred_alsax)
        acc1 = accuracy_score(y_true, y_pred_sax)

        sys.stdout.write(
            f"\rAccuracy ALSAX-VSM = {acc:.4f} | Accuracy SAX-VSM = {acc1:.4f} | advancement : {(i+1)/n*100:.2f}%"
        )
        sys.stdout.flush()

    metrics = {
    "ALSAX_accuracy": accuracy_score(y_true, y_pred_alsax),
    "ALSAX_f1_macro": f1_score(y_true, y_pred_alsax, average="macro"),
    "ALSAX_precision_macro": precision_score(y_true, y_pred_alsax, average="macro"),
    "ALSAX_recall_macro": recall_score(y_true, y_pred_alsax, average="macro"),

    "SAX_accuracy": accuracy_score(y_true, y_pred_sax),
    "SAX_f1_macro": f1_score(y_true, y_pred_sax, average="macro"),
    "SAX_precision_macro": precision_score(y_true, y_pred_sax, average="macro"),
    "SAX_recall_macro": recall_score(y_true, y_pred_sax, average="macro"),
    }

    df = pd.DataFrame([metrics])
    df.to_csv(f"./results_metrics_{Dataset}.csv", index=False)
    