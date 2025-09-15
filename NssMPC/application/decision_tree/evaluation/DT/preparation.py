import joblib
import numpy as np
import scipy
from sklearn.datasets import load_iris, load_wine, load_digits, load_breast_cancer, load_diabetes
from sklearn import tree
import pandas as pd
import torch


synthetic_datasets = []
synthetic_models = []
sample_sizes = [10000, 20000, 30000, 40000, 50000]
feature_sizes = [10, 15, 20, 25, 30]
depths = [2, 3, 4, 5, 6]
for n_samples in sample_sizes:
    for n_features in feature_sizes:
        synthetic_datasets.append(f'synthetic_n{n_samples}_f{n_features}')
        for depth in depths:
            synthetic_models.append(f'inference_synthetic_n{n_samples}_f{n_features}_d{depth}')

def load_datasets(datasets):
    if datasets in ['iris', 'wine', 'breast_cancer', 'digits', 'diabetes']:
        data = eval(f'load_{datasets}()')
        return data.data, data.target
    elif datasets == 'boston':
        data = pd.read_csv('../../data/boston.csv')
        data = data.values
        x = data[:, :-1]
        y = (data[:, -1] * 10).astype(int)
        return x, y
    elif datasets == 'spambase':
        data = pd.read_csv('../../data/spambase.data')
        data = data.values
        x = data[:, :-1]
        y = data[:, -1].astype(int)
        return x, y
    elif datasets == 'mnist':
        mnist = scipy.io.loadmat('../../data/mnist-original.mat')
        x = mnist['data'].T
        y = mnist['label'].T.squeeze()
        return x, y
    elif 'synthetic' in datasets:
        X_train, X_test, y_train, y_test, _ = torch.load(f'../../data/{datasets}.pth')
        X = torch.cat([X_train, X_test], dim=0)
        y = torch.cat([y_train, y_test], dim=0)
        return X, y
    else:
        print('Unsupported datasets')


def train_model(data, target, max_depth=None, max_features=None):
    """sk_learn 决策树模型"""
    clf = tree.DecisionTreeClassifier(criterion="gini",
                                      splitter="best",
                                      max_depth=max_depth,
                                      min_samples_split=2,
                                      min_samples_leaf=1,
                                      min_weight_fraction_leaf=0.,
                                      max_features=max_features,
                                      random_state=42,
                                      max_leaf_nodes=None,
                                      min_impurity_decrease=0.,
                                      class_weight=None,
                                      ccp_alpha=0.0)  # sk-learn的决策树模型
    clf = clf.fit(data, target)
    return clf


def print_info(clf):
    print("depth", clf.get_depth())
    unique_feature = np.unique(clf.tree_.feature)
    num_of_used_feature = len(unique_feature)
    if -2 in unique_feature:
        num_of_used_feature -= 1
    print("used features", num_of_used_feature)
    print("total features", clf.tree_.n_features)
    print("nodes", clf.tree_.children_left.shape[0])


def train_datasets(datasets):
    """sk_learn 模型训练"""
    max_depth = {'iris': None, 'wine': 5, 'breast_cancer': 7, 'digits': 15, 'diabetes': 28, 'boston': 30,
                 'spambase': 17, 'synthetic_n10000_f30': 8}
    sample_sizes = [2000, 4000, 6000, 8000, 10000]
    feature_sizes = [10, 15, 20, 25, 30]
    max_features = {'iris': None, 'wine': 7, 'breast_cancer': 12, 'digits': 47, 'diabetes': 10, 'boston': 13,
                    'spambase': 57}
    if datasets == "mnist":
        clf = joblib.load("./mnist_dt_model.pkl")
    elif datasets in max_depth.keys():
        data, target = load_datasets(datasets)
        clf = train_model(data, target, max_depth=max_depth[datasets], max_features=max_features.get(datasets, None))
    else:
        print('Unsupported datasets')
        return
    print_info(clf)
    return clf


def train_synthetic_datasets():    
    for sample_size in sample_sizes:
        for feature_size in feature_sizes:
            data, target = load_datasets(f'synthetic_n{sample_size}_f{feature_size}')
            for depth in depths:
                clf = train_model(data, target, max_depth=depth)
                print_info(clf)
                joblib.dump(clf, f'../../model/inference_synthetic_n{sample_size}_f{feature_size}_d{depth}.pkl')
                
                
if __name__ == "__main__":
    train_synthetic_datasets()