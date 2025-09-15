import os.path
import warnings
import numpy as np
import torch
from sklearn import datasets
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris, load_digits, load_breast_cancer, load_wine, load_diabetes, make_classification
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder, KBinsDiscretizer, MinMaxScaler
import scipy.io
import pandas as pd


warnings.filterwarnings("ignore")


def unique_values_by_column(matrix):
    # print(matrix.shape)
    unique_vals = [torch.unique(matrix[:, i]).unsqueeze(-1) for i in range(matrix.size(1))]
    # torch.cat(unique_vals, dim=1)
    return unique_vals


# data processing
def config_dataset():
    # import numpy as np
    # import torch
    # from sklearn.model_selection import train_test_split
    # from sklearn.datasets import load_iris, load_breast_cancer, load_wine, load_digits
    # from sklearn.preprocessing import KBinsDiscretizer
    def save(threshold, data, data_name):
        m = len(data[0])
        m0 = m // 2
        # print(data[:, 0:m0])
        # print(data[:, m0:])
        client_data = np.zeros(data.shape)
        client_data[:, 0:m0] = data[:, 0:m0]
        server_data = np.zeros(data.shape)
        server_data[:, m0:] = data[:, m0:]
        server_data = torch.tensor(server_data, dtype=torch.int64)
        client_data = torch.tensor(client_data, dtype=torch.int64)

        client_file_path = f'./data/{data_name}_client_data.pth'
        server_file_path = f'./data/{data_name}_server_data.pth'
        torch.save((m0, threshold, client_data), client_file_path)
        torch.save((m0, threshold, server_data), server_file_path)


    '''iris'''
    iris = load_iris()
    X, y = iris.data, iris.target
    # 归一化
    # scaler = MinMaxScaler(feature_range=(0, 1))
    # X = scaler.fit_transform(X)

    # 离散化
    # num_bins = 18
    # binner = KBinsDiscretizer(n_bins=num_bins, encode='ordinal', strategy="uniform")
    # X = binner.fit_transform(X)

    # 使用 VarianceThreshold 移除常量特征
    selector = VarianceThreshold(threshold=0)  # 0 表示移除方差为 0 的特征，即常量特征
    X_reduced = selector.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=2023)
    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)
    data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
    thresholds = unique_values_by_column(data)
    torch.save((X_train, X_test, y_train, y_test, thresholds), './data/iris.pth')

    '''digits'''
    digits = load_digits()
    X, y = digits.data, digits.target

    # 离散化
    # num_bins = 16
    # binner = KBinsDiscretizer(n_bins=num_bins, encode='ordinal', strategy="uniform")
    # X = binner.fit_transform(X)

    # 使用 VarianceThreshold 移除常量特征
    selector = VarianceThreshold(threshold=0)  # 0 表示移除方差为 0 的特征，即常量特征
    X_reduced = selector.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=2023)

    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)
    data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
    thresholds = unique_values_by_column(data)
    torch.save((X_train, X_test, y_train, y_test, thresholds), './data/digits.pth')

    '''breast_cancer'''
    breast_cancer = load_breast_cancer()
    X, y = breast_cancer.data, breast_cancer.target

    # num_bins = 18
    # binner = KBinsDiscretizer(n_bins=num_bins, encode='ordinal', strategy="uniform")
    # X = binner.fit_transform(X)

    # 使用 VarianceThreshold 移除常量特征
    selector = VarianceThreshold(threshold=0)  # 0 表示移除方差为 0 的特征，即常量特征
    X_reduced = selector.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=2023)
    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)
    data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
    thresholds = unique_values_by_column(data)
    torch.save((X_train, X_test, y_train, y_test, thresholds), './data/breast_cancer.pth')

    '''mnist'''
    mnist = scipy.io.loadmat('./data/mnist-original.mat')
    X = mnist['data'].T
    y = mnist['label'].T.squeeze()

    # 使用 VarianceThreshold 移除常量特征
    selector = VarianceThreshold(threshold=0)  # 0 表示移除方差为 0 的特征，即常量特征
    X_reduced = selector.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=2023)
    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)
    data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
    thresholds = unique_values_by_column(data)
    torch.save((X_train, X_test, y_train, y_test, thresholds), './data/mnist.pth')

    '''wine'''
    wine = load_wine()
    X, y = wine.data, wine.target

    # 归一化
    # scaler = MinMaxScaler(feature_range=(0, 1))
    # X = scaler.fit_transform(X)

    # 离散化
    # num_bins = 18
    # binner = KBinsDiscretizer(n_bins=num_bins, encode='ordinal', strategy="uniform")
    # X = binner.fit_transform(X)

    # 使用 VarianceThreshold 移除常量特征
    selector = VarianceThreshold(threshold=0)  # 0 表示移除方差为 0 的特征，即常量特征
    X_reduced = selector.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=2023)
    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)
    data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
    thresholds = unique_values_by_column(data)
    torch.save((X_train, X_test, y_train, y_test, thresholds), './data/wine.pth')

    '''diabetes'''
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target

    # 归一化
    # scaler = MinMaxScaler(feature_range=(0, 1))
    # X = scaler.fit_transform(X)

    # 离散化
    # num_bins = 18
    # binner = KBinsDiscretizer(n_bins=num_bins, encode='ordinal', strategy="uniform")
    # X = binner.fit_transform(X)

    # 使用 VarianceThreshold 移除常量特征
    selector = VarianceThreshold(threshold=0)  # 0 表示移除方差为 0 的特征，即常量特征
    X_reduced = selector.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=2023)
    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)
    data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
    thresholds = unique_values_by_column(data)
    torch.save((X_train, X_test, y_train, y_test, thresholds), './data/diabetes.pth')

    '''boston'''
    data = pd.read_csv('./data/boston.csv')
    data = data.values
    X = data[:, :-1]
    y = data[:, -1]

    # 归一化
    # scaler = MinMaxScaler(feature_range=(0, 1))
    # X = scaler.fit_transform(X)

    # 离散化
    # num_bins = 18
    # binner = KBinsDiscretizer(n_bins=num_bins, encode='ordinal', strategy="uniform")
    # X = binner.fit_transform(X)

    # 使用 VarianceThreshold 移除常量特征
    selector = VarianceThreshold(threshold=0)  # 0 表示移除方差为 0 的特征，即常量特征
    X_reduced = selector.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=2023)
    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)
    data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
    thresholds = unique_values_by_column(data)
    torch.save((X_train, X_test, y_train, y_test, thresholds), './data/boston.pth')

    ''' Spambase '''
    url = './data/spambase.data'

    df = pd.read_csv(url)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    # 使用 VarianceThreshold 移除常量特征
    selector = VarianceThreshold(threshold=0)  # 0 表示移除方差为 0 的特征，即常量特征
    X_reduced = selector.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=2023)
    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)
    data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
    thresholds = unique_values_by_column(data)
    torch.save((X_train, X_test, y_train, y_test, thresholds), './data/spambase.pth')


def config_synthetic_dataset():
    # sample_sizes = [2000, 4000, 6000, 8000, 10000]
    # feature_sizes = [10, 15, 20, 25, 30]
    sample_sizes = [10000, 20000, 30000, 40000, 50000]
    feature_sizes = [10, 15, 20, 25, 30]
    num_bins = 8
    num_classes = 2

    for n_samples in sample_sizes:
        for n_features in feature_sizes:
            n_informative = max(2, n_features // 2)
            n_redundant = max(1, n_features // 4)
            X, y = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=n_informative,
                n_redundant=n_redundant,
                n_classes=num_classes,
                random_state=2023
            )
            # 分箱离散化
            binner = KBinsDiscretizer(n_bins=num_bins, encode='ordinal', strategy="uniform")
            X = binner.fit_transform(X)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2023)
            X_train = torch.tensor(X_train)
            X_test = torch.tensor(X_test)
            y_train = torch.tensor(y_train)
            y_test = torch.tensor(y_test)
            data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
            thresholds = unique_values_by_column(data)
            file_name = f'./data/synthetic_n{n_samples}_f{n_features}.pth'
            torch.save((X_train, X_test, y_train, y_test, thresholds), file_name)


    
def config_synthetic_dataset_for_comparison():
    sample_sizes = [256, 512, 1024, 2048, 4096, 8192]
    feature_sizes = [2]
    num_classes = 2

    for n_samples in sample_sizes:
        for n_features in feature_sizes:
            n_informative = 2
            n_redundant = 0
            X, y = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=n_informative,
                n_redundant=n_redundant,
                n_classes=num_classes,
                random_state=2023
            )
            _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=2023)
            X_train = torch.tensor(X)
            X_test = torch.tensor(X_test)
            y_train = torch.tensor(y)
            y_test = torch.tensor(y_test)
            data = torch.cat((X_train, y_train.unsqueeze(1)), dim=1)
            thresholds = unique_values_by_column(data)
            file_name = f'./data/synthetic_n{n_samples}_f{n_features}.pth'
            torch.save((X_train, X_test, y_train, y_test, thresholds), file_name)


if __name__ == '__main__':
    from pathlib import Path

    data_path = "./data"
    model_path = "./model"
    if not os.path.exists(data_path):
        Path(data_path).mkdir(parents=True, exist_ok=True)
    if not os.path.exists(model_path):
        Path(model_path).mkdir(parents=True, exist_ok=True)

    # config_dataset()
    config_synthetic_dataset()
    # config_synthetic_dataset_for_comparison()
