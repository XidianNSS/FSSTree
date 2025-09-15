import os
import torch
from NssMPC.common.utils import get_time
from NssMPC.config import DEVICE
from NssMPC.application.decision_tree.secure_version.tree_config import datasets, divisors, tree_depth, synthetic_datasets

# 日志相关
import logging
from datetime import datetime

# 确保log目录存在
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'log')
os.makedirs(LOG_DIR, exist_ok=True)

# 日志文件名按时间和进程区分
log_filename = os.path.join(LOG_DIR, f"decision_tree_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    filename=log_filename,
    filemode='a',
    format='%(asctime)s %(levelname)s: %(message)s',
    level=logging.INFO
)
def log_print(*args, **kwargs):
    msg = ' '.join(str(a) for a in args)
    print(msg, **kwargs)
    logging.info(msg)


# 定义树节点
class TreeNode:
    def __init__(self, feature=None, threshold=None, classification=None):
        self.feature = feature  # 分裂特征索引
        self.threshold = threshold  # 分裂阈值
        self.classification = classification  # 叶子节点的类别


# 定义决策树分类器
class DecisionTreeCART:
    def __init__(self, depth=100, divisor=1):
        self.depth = depth
        self.tree = [TreeNode() for _ in range(2 ** self.depth - 1)]
        self.ny = None
        self.divisor = divisor

    # 计算基尼不纯度
    def gini(self, left_mask, right_mask, n_samples):
        Dl = left_mask.sum(dim=0) / self.divisor
        Dr = right_mask.sum(dim=0) / self.divisor

        # Dl_square = Dl * Dl
        # Dr_square = Dr * Dr
        Dl_square = (Dl + n_samples * 1e-6) * (Dl + n_samples * 1e-6)
        Dr_square = (Dr + n_samples * 1e-6) * (Dr + n_samples * 1e-6)

        Dlk = (self.ny.T) @ left_mask / self.divisor
        Drk = (self.ny.T) @ right_mask / self.divisor

        # Dlk_square = (Dlk * Dlk).sum(dim=0)
        # Drk_square = (Drk * Drk).sum(dim=0)
        Dlk_square = ((Dlk + 1e-6) * (Dlk + 1e-6)).sum(dim=0)
        Drk_square = ((Drk + 1e-6) * (Drk + 1e-6)).sum(dim=0)
        # print(Dlk_square)
        # print(Drk_square)
        # print(Dl_square)
        # print(Dr_square)
        # print(Dlk_square / Dl_square)
        # print(Drk_square / Dr_square)
        gini = Dl * (1 - Dlk_square / Dl_square) + Dr * (1 - Drk_square / Dr_square)
        # gini = Dr * (Dl - Dlk_square) + Dl * (Dr - Drk_square)
        # print('gini', gini)
        return gini

    # 寻找最佳分裂
    def best_split(self, x, y, thresholds, weight):
        each_best_threshold = []
        each_best_gini = []
        n_samples, n_features = x.shape

        for i in range(len(thresholds) - 1):
            le = x[:, i].reshape(-1, 1) <= thresholds[i]
            left_mask = weight.reshape(-1, 1) * le
            right_mask = weight.reshape(-1, 1) - left_mask

            gini = self.gini(left_mask, right_mask, n_samples)

            g, t = _min_with_index(gini, thresholds[i])

            each_best_gini.append(g.view(-1))
            each_best_threshold.append(t.view(-1))

        each_best_threshold_matrix = torch.cat(each_best_threshold, dim=0)
        each_best_gini_matrix = torch.cat(each_best_gini, dim=0)

        _, best_m, best_t = _min_with_index_threshold(each_best_gini_matrix, torch.arange(n_features),
                                                      each_best_threshold_matrix)

        return best_m, best_t

    # 递归构建树
    def build_tree(self, x, y, thresholds, weight, idx=0):
        if idx < 2 ** (self.depth - 1) - 1:
            # 找到最佳分裂
            feature, threshold = self.best_split(x, y, thresholds, weight)

            self.tree[idx].feature = feature.int()
            self.tree[idx].threshold = threshold

            # 递归构建子树
            le = (x[:, feature.int()] <= threshold).int()

            left_weight = weight * le
            right_weight = weight - left_weight

            log_print(f" the {idx}-node has been completed!")

            self.build_tree(x, y, thresholds, left_weight, 2 * idx + 1)
            self.build_tree(x, y, thresholds, right_weight, 2 * idx + 2)
        elif idx < 2 ** self.depth - 1:
            # 最多的类别作为分类结果
            y_sum = weight @ self.ny
            y_sum = y_sum.squeeze(0)
            labels = thresholds[-1].view(-1)
            _, y = _min_with_index(0 - y_sum, labels)
            self.tree[idx].classification = y
            log_print(f" the {idx}-leaf has been completed!")

    # 拟合模型
    def fit(self, x, y, thresholds):
        n, _ = x.shape
        weight = torch.ones(size=(n,))
        self.ny = (y.reshape(-1, 1) == thresholds[-1]).float()
        self.build_tree(x, y, thresholds, weight)

    # 预测
    def predict(self, x, idx=0):
        if idx < 2 ** (self.depth - 1) - 1:
            if x[self.tree[idx].feature] <= self.tree[idx].threshold:
                idx = 2 * idx + 1
            else:
                idx = 2 * idx + 2
            return self.predict(x, idx)
        else:
            return self.tree[idx].classification


def _min_with_index(x, indices, dim=0):
    """
    获取最小值及分类
    :param x: 每类元素的个数
    :param indices: 分类
    :param dim:
    :return:
        :param x: 最小值
        :param indices: 最小值对应分类
    """

    def min_(inputs, indices):
        # 初始化索引
        if inputs.shape[0] == 1:
            return inputs, indices
        if inputs.shape[0] % 2 == 1:
            inputs_ = inputs[-1:]
            inputs = torch.cat([inputs, inputs_], 0)
            indices_ = indices[-1:]
            indices = torch.cat([indices, indices_], 0)
        inputs_0 = inputs[0::2]
        inputs_1 = inputs[1::2]
        indices_0 = indices[0::2]
        indices_1 = indices[1::2]

        b = (inputs_0 < inputs_1).int()  # x<y=b
        min_values = b * inputs_0 + (1 - b) * inputs_1
        min_indices = b * indices_0 + (1 - b) * indices_1
        return min_values, min_indices  # 仅保留胜出的索引

    if dim is None:
        x = x.flatten()
        indices = indices.flatten()
    else:
        x = x.transpose(dim, 0)
        indices = indices.transpose(dim, 0)
    if x.shape[0] == 1:
        return x.transpose(dim, 0).squeeze(-1), indices.transpose(dim, 0).squeeze(-1)
    else:
        x, indices = min_(x, indices)
    # 需要适当调整最后的转置和索引选择以匹配原始维度
    return _min_with_index(x.transpose(0, dim), indices.transpose(0, dim), dim)


def _min_with_index_threshold(x, indices, thresholds, dim=0):
    def min_(inputs, indices, thresholds):
        # 初始化索引
        if inputs.shape[0] == 1:
            return inputs, indices, thresholds
        if inputs.shape[0] % 2 == 1:
            inputs_ = inputs[-1:]
            inputs = torch.cat([inputs, inputs_], 0)
            indices_ = indices[-1:]
            indices = torch.cat([indices, indices_], 0)
            thresholds_ = thresholds[-1:]
            thresholds = torch.cat([thresholds, thresholds_], 0)

        inputs_0 = inputs[0::2]
        inputs_1 = inputs[1::2]
        indices_0 = indices[0::2]
        indices_1 = indices[1::2]
        thresholds_0 = thresholds[0::2]
        thresholds_1 = thresholds[1::2]

        b = (inputs_0 < inputs_1).float()  # x<y=b

        min_values = b * inputs_0 + (1 - b) * inputs_1
        min_indices = b * indices_0 + (1 - b) * indices_1
        min_thresholds = b * thresholds_0 + (1 - b) * thresholds_1
        return min_values, min_indices, min_thresholds  # 仅保留胜出的索引

    if dim is None:
        x = x.flatten()
        indices = indices.flatten()
        thresholds = thresholds.flatten()
    else:
        x = x.transpose(dim, 0)
        indices = indices.transpose(dim, 0)
        thresholds = thresholds.transpose(dim, 0)
    if x.shape[0] == 1:
        return x.transpose(dim, 0).squeeze(-1), indices.transpose(dim, 0).squeeze(-1), thresholds.transpose(dim,
                                                                                                            0).squeeze(
            -1)
    else:
        x, indices, thresholds = min_(x, indices, thresholds)
    # 需要适当调整最后的转置和索引选择以匹配原始维度
    return _min_with_index_threshold(x.transpose(0, dim), indices.transpose(0, dim), thresholds.transpose(0, dim), dim)


def main(dataset, depth):
    # 加载数据集
    X_train, X_test, y_train, y_test, thresholds = torch.load(f'../data/{dataset}.pth')
    X_train.to(DEVICE)
    X_test.to(DEVICE)
    y_train.to(DEVICE)
    y_test.to(DEVICE)
    for i in range(len(thresholds)):
        thresholds[i] = torch.reshape(thresholds[i], (-1,))
        thresholds[i].to(DEVICE)

    # 训练决策树
    tree = DecisionTreeCART(depth=depth)

    get_time(tree.fit, X_train, y_train, thresholds)

    # 保存模型
    if os.path.exists("../model"):
        torch.save(tree, f"../model/{dataset}_plain_model.pth")
    else:
        os.mkdir("../model")
        torch.save(tree, f"../model/{dataset}_plain_model.pth")

    # 加载模型
    tree = torch.load(f'../model/{dataset}_plain_model.pth', weights_only=False)

    # 预测
    y_pred = [tree.predict(x) for x in X_test]
    y_pred = torch.tensor(y_pred)

    # 计算准确率
    accuracy = (y_pred == y_test).float().mean().item()
    log_print(f"准确率: {accuracy * 100:.2f}%")


# 示例使用（多分类）
if __name__ == "__main__":
    for depth in tree_depth:
        for dataset in synthetic_datasets:
            log_print(f"Processing dataset: {dataset} with tree depth: {depth}")
            main(dataset, depth)