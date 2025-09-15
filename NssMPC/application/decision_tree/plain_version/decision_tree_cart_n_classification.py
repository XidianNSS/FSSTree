import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.datasets import load_iris

from NssMPC.application.decision_tree.preparation import load_datasets, train_model
from NssMPC.common.utils import get_time


# 定义树节点
class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature          # 分裂特征索引
        self.threshold = threshold      # 分裂阈值
        self.left = left                # 左子树
        self.right = right              # 右子树
        self.value = value              # 叶子节点的类别

# 定义决策树分类器
class DecisionTreeCART:
    def __init__(self, max_depth=100, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    # 计算基尼不纯度
    def gini(self, y):
        classes = torch.unique(y)
        impurity = 1.0
        for cls in classes:
            p = (y == cls).sum().float() / len(y)
            impurity -= p ** 2
        return impurity

    # 寻找最佳分裂
    def best_split(self, X, y):
        best_gini = float('inf')
        best_feature = None
        best_threshold = None

        n_samples, n_features = X.shape

        for feature in range(n_features):
            # 排序特征值和对应的标签
            thresholds, indices = torch.sort(X[:, feature])
            y_sorted = y[indices]

            # 遍历所有可能的分裂点
            for i in range(1, n_samples):
                # 如果当前样本与前一个样本的标签相同，跳过以避免不必要的分裂
                if y_sorted[i] == y_sorted[i - 1]:
                    continue
                threshold = (thresholds[i] + thresholds[i - 1]) / 2

                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold

                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                gini_left = self.gini(y[left_mask])
                gini_right = self.gini(y[right_mask])
                weighted_gini = (left_mask.sum() * gini_left + right_mask.sum() * gini_right) / n_samples

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    # 递归构建树
    def build_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        num_classes = len(torch.unique(y))

        # 终止条件
        if (depth >= self.max_depth or num_classes == 1 or n_samples < self.min_samples_split):
            # 叶子节点，返回最常见的类别
            most_common = torch.mode(y).values.item()
            return TreeNode(value=most_common)

        # 找到最佳分裂
        feature, threshold = self.best_split(X, y)
        if feature is None:
            most_common = torch.mode(y).values.item()
            return TreeNode(value=most_common)

        # 分裂数据
        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold

        left_subtree = self.build_tree(X[left_mask], y[left_mask], depth + 1)
        right_subtree = self.build_tree(X[right_mask], y[right_mask], depth + 1)

        return TreeNode(feature, threshold, left_subtree, right_subtree)

    # 拟合模型
    def fit(self, X, y):
        self.root = self.build_tree(X, y)

    # 预测单个样本
    def predict_sample(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self.predict_sample(x, node.left)
        else:
            return self.predict_sample(x, node.right)

    # 预测
    def predict(self, X):
        return torch.tensor([self.predict_sample(x, self.root) for x in X])

# 示例使用（多分类）
if __name__ == "__main__":
    # # 生成示例数据（多分类）
    # iris = load_iris()
    # X, y = iris.data, iris.target
    # X = torch.tensor(X)+
    # y = torch.tensor(y)
    #
    # # 拆分训练集和测试集
    # train_size = int(0.8 * len(X))
    # X_train, X_test = X[:train_size], X[train_size:]
    # y_train, y_test = y[:train_size], y[train_size:]

    X_train, X_test, y_train, y_test, _ = torch.load(f'./data/iris.pth')
    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)
    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)

    # 训练决策树
    tree = DecisionTreeCART(max_depth=4, min_samples_split=2)
    get_time(tree.fit, X_train, y_train)

    sk_tree = get_time(train_model, X_train, y_train)
    # 预测
    # y_pred = get_time(tree.predict, X_test)

    # 计算准确率
    # accuracy = (y_pred == y_test).float().mean().item()
    # print(f"准确率: {accuracy * 100:.2f}%")

    # 预测
    y_pred = get_time(sk_tree.predict, X_test)

    # 计算准确率
    accuracy = (y_pred == y_test).float().mean().item()
    print(f"准确率: {accuracy * 100:.2f}%")