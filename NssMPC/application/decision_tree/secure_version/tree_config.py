# 决策树配置
datasets = ['iris', 'wine', 'breast_cancer', 'digits', 'spambase']

divisors = {
    'iris': 10,
    'wine': 10,
    'breast_cancer': 100,
    'digits': 100,
    'spambase': 1000
}

synthetic_datasets = []
# sample_sizes = [2000, 4000, 6000, 8000, 10000]
# feature_sizes = [10, 15, 20, 25, 30]
# sample_sizes = [256, 512, 1024, 2048, 4096, 8192]
# feature_sizes = [2]
sample_sizes = [10000, 20000, 30000, 40000, 50000]
feature_sizes = [10, 15, 20, 25, 30]

for n_samples in sample_sizes:
    for n_features in feature_sizes:
        synthetic_datasets.append(f'synthetic_n{n_samples}_f{n_features}')
        divisors[f'synthetic_n{n_samples}_f{n_features}'] = n_samples

tree_depth = [2, 3, 4, 5, 6, 7, 8]