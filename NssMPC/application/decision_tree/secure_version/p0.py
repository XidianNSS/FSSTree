import os
import torch
from NssMPC import ReplicatedSecretSharing, RingTensor
from NssMPC.application.decision_tree.secure_version.decision_tree import DecisionTreeCART
from NssMPC.common.utils import get_time, comm_count
from NssMPC.config import DEVICE
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import open
from NssMPC.secure_model.mpc_party import HonestMajorityParty
from tree_config import datasets, divisors, tree_depth, synthetic_datasets


def main(dataset, depth):
    # 数据加载
    X_train, X_test, y_train, y_test, thresholds = torch.load(f'../data/{dataset}.pth')
    X_train = ReplicatedSecretSharing.gen_and_share(RingTensor.convert_to_ring(X_train), party)
    y_train = ReplicatedSecretSharing.gen_and_share(RingTensor.convert_to_ring(y_train * 1.0), party)
    for i in range(len(thresholds)):
        thresholds[i] = torch.reshape(thresholds[i], (-1,))
        thresholds[i] = ReplicatedSecretSharing.gen_and_share(RingTensor.convert_to_ring(thresholds[i]), party)
    n, num_feature = X_train.shape
    weight = RingTensor.ones(size=(n,), dtype=X_train.dtype)
    num_feature = ReplicatedSecretSharing.gen_and_share(RingTensor.convert_to_ring(torch.arange(num_feature)), party)
    weight = ReplicatedSecretSharing.gen_and_share(weight, party)
    ny = (y_train.reshape(-1, 1) == thresholds[-1])

    # 训练决策树
    tree = DecisionTreeCART(depth=depth, divisor=divisors[dataset])

    comm_count(party.communicator, get_time,tree.secure_fit, X_train, ny, thresholds, weight, num_feature)

    # 保存模型
    if os.path.exists("../model"):
        torch.save(tree, f"../model/{dataset}_secure_party0_model.pth")
    else:
        os.mkdir("../model")
        torch.save(tree, f"../model/{dataset}_secure_party0_model.pth")

    # 加载模型
    tree = torch.load(f"../model/{dataset}_secure_party0_model.pth", weights_only=False)
    tree_list = tree.tree
    tree_plain = DecisionTreeCART(depth=depth)

    # 恢复明文模型
    i = 0
    for node in tree_list:
        if node.feature is not None:
            node.feature.party = party
            node.threshold.party = party
            node.feature.dtype = 'int'
            tree_plain.tree[i].feature = open(node.feature).convert_to_real_field().unsqueeze(-1)
            tree_plain.tree[i].threshold = open(node.threshold).convert_to_real_field().unsqueeze(-1)
        elif node.classification is not None:
            node.classification.party = party
            tree_plain.tree[i].classification = open(node.classification).convert_to_real_field().unsqueeze(-1)
        i += 1

    # 预测
    y_pred = [tree_plain.predict(x.to(DEVICE)) for x in X_test]
    y_pred = torch.tensor(y_pred)

    # 计算准确率
    accuracy = (y_pred == y_test).float().mean().item()
    print(f"准确率: {accuracy * 100:.2f}%")


# party 初始化
party = HonestMajorityParty(0)
party.set_conditional_oblivious_selection_provider()
party.set_multiplication_provider()
party.set_trunc_provider()
party.set_oblivious_selection_provider()
party.set_div_provider()
party.online()

for depth in tree_depth:
    for dataset in synthetic_datasets:
    # for dataset in datasets:
        print(f"Processing dataset: {dataset} with tree depth: {depth}")
        main(dataset, depth)

party.close()