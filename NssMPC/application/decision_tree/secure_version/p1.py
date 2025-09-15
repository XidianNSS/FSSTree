import os
import torch
from NssMPC.application.decision_tree.secure_version.decision_tree import DecisionTreeCART
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import open
from NssMPC.secure_model.mpc_party import HonestMajorityParty
from tree_config import datasets, divisors, tree_depth, synthetic_datasets
from NssMPC.common.utils import get_time, comm_count


def main(dataset, depth):
    # 接收数据分享值
    X_train = party.receive(0)
    y_train = party.receive(0)
    _, n = X_train.shape
    thresholds = []
    for i in range(n + 1):
        thresholds.append(party.receive(0))
    num_feature = party.receive(0)
    weight = party.receive(0)
    ny = (y_train.reshape(-1, 1) == thresholds[-1])

    # 训练决策树
    tree = DecisionTreeCART(depth=depth, divisor=divisors[dataset])

    comm_count(party.communicator, get_time,tree.secure_fit, X_train, ny, thresholds, weight, num_feature)

    # 保存模型
    if os.path.exists("../model"):
        torch.save(tree, f"../model/{dataset}_secure_party1_model.pth")
    else:
        os.mkdir("../model")
        torch.save(tree, f"../model/{dataset}_secure_party1_model.pth")

    # 加载模型
    tree = torch.load(f"../model/{dataset}_secure_party1_model.pth", weights_only=False)
    tree_list = tree.tree
    tree_plain = DecisionTreeCART(depth=depth)

    # 恢复明文模型
    i = 0
    for node in tree_list:
        if node.feature:
            node.feature.party = party
            node.threshold.party = party
            node.feature.dtype = 'int'
            tree_plain.tree[i].feature = open(node.feature)
            tree_plain.tree[i].threshold = open(node.threshold)
        elif node.classification:
            node.classification.party = party
            tree_plain.tree[i].classification = open(node.classification)
        i += 1


# party 初始化
party = HonestMajorityParty(1)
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
