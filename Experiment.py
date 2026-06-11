from Empirical_SAX.parameters_experiment import SAXVSM , ALSAXVSM , load_dataset

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score , balanced_accuracy_score
import pandas as pd
import argparse

import os
import joblib

def save_experiment(model, exp_name):
    os.makedirs("saved_models", exist_ok=True)
    path = f"saved_models/{exp_name}.pkl"
    joblib.dump(model, path)

if __name__ == "__main__":
        
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Coffee")

    args = parser.parse_args()

    Dataset = args.dataset
    method = 'paa' #méthode de réduction 
    win = 30      #taille de la window
    paa_size = 8  #taille des TS réduites
    alpha = 4    #taille de l'alphabet

    #window_size = 100  #il faut len(TS)>window_size>size_of_patterns pour que ça marche
                      #On va choisir window_size=30% len(TS) et size_of_patterns = 40% window_size

    stride = 1

    print(f"Loading {Dataset} dataset with aeon...")
    X_train, y_train, X_test, y_test = load_dataset(Dataset)


    model = ALSAXVSM(
    win=win,        # sliding window
    paa_size=paa_size,    # PAA segments
    alpha=alpha,       # alphabet size
    X=X_train,      # training data for breakpoints
    reduction_method=method
    )

    model1 = SAXVSM(
    win=win,        # sliding window
    paa_size=paa_size,    # PAA segments
    alpha=alpha,       # alphabet size
    reduction_method=method
    )

    print("Training...")
    model.fit(y_train)
    model1.fit(X_train,y_train)


    save_experiment(model, f"{Dataset}_ALSAX")
    save_experiment(model1, f"{Dataset}_SAX")


    print("Testing...")
    y_pred = [model.predict(ts) for ts in X_test]
    y1_pred = [model1.predict(ts) for ts in X_test] 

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

    n = len(X_test)

    for i in range(n):

        pred1 = model.fit(X_test[i])
        pred2 = model1.fit(X_test[i])
        true  = y_test[i]

        y_true.append(true)
        y_pred_alsax.append(pred1)
        y_pred_sax.append(pred2)

        acc  = accuracy_score(y_true, y_pred_alsax)
        acc1 = accuracy_score(y_true, y_pred_sax)
        '''

        sys.stdout.write(
            f"\rAccuracy ALSAX-VSM = {acc:.4f} | Accuracy SAX-VSM = {acc1:.4f} | advancement : {(i+1)/n*100:.2f}%"
        )
        sys.stdout.flush()
        '''

    metrics = {
    "ALSAX_accuracy": accuracy_score(y_true, y_pred_alsax),
    "ALSAX_f1_macro": f1_score(y_true, y_pred_alsax, average="macro"),
    "ALSAX_precision_macro": precision_score(y_true, y_pred_alsax, average="macro"),
    "ALSAX_recall_macro": recall_score(y_true, y_pred_alsax, average="macro"),
    "ALSAX_balanced_accuracy": balanced_accuracy_score(y_true, y_pred_alsax),

    "SAX_accuracy": accuracy_score(y_true, y_pred_sax),
    "SAX_f1_macro": f1_score(y_true, y_pred_sax, average="macro"),
    "SAX_precision_macro": precision_score(y_true, y_pred_sax, average="macro"),
    "SAX_recall_macro": recall_score(y_true, y_pred_sax, average="macro"),
    "SAX_balanced_accuracy": balanced_accuracy_score(y_true, y_pred_sax)
    }

    df = pd.DataFrame([metrics])
    df.to_csv(f"./Resultats/results_metrics_{Dataset}.csv", index=False)