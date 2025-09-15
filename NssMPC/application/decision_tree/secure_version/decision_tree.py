import time

from NssMPC import ReplicatedSecretSharing
from NssMPC.config.runtime import MAC_BUFFER
from NssMPC.crypto.primitives.oblivious_transfer.oblivious_select_dpf import ObliviousSelect
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import MACKey
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb_with_os import MSBWithOS
from NssMPC.crypto.protocols.replicated_secret_sharing.semi_honest_functional import mul_with_out_trunc
# from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import open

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
        self.num_feature = None
        self.divisor = divisor

    # 计算基尼不纯度
    def secure_gini(self, left_mask: ReplicatedSecretSharing, right_mask: ReplicatedSecretSharing, n_samples):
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
        # print(open(Dlk_square).convert_to_real_field())
        # print(open(Drk_square).convert_to_real_field())
        # print(open(Dl_square).convert_to_real_field())
        # print(open(Dr_square).convert_to_real_field())
        # print(open(Dlk_square / Dl_square).convert_to_real_field())
        # print(open(Drk_square / Dr_square).convert_to_real_field())
        gini = Dl * (-(Dlk_square / Dl_square) + 1) + Dr * (-(Drk_square / Dr_square) + 1)
        # gini = Dr * (Dl - Dlk_square) + Dl * (Dr - Drk_square)
        # print('gini', open(gini).convert_to_real_field())
        return gini

    # 寻找最佳分裂
    def secure_best_split(self, x: ReplicatedSecretSharing, thresholds, weight: ReplicatedSecretSharing):
        each_best_threshold = []
        each_best_gini = []
        n_samples, n_features = x.shape

        for i in range(len(thresholds) - 1):
            le = x[:, i].reshape(-1, 1) <= thresholds[i]
            left_mask = weight.reshape(-1, 1) * le
            right_mask = weight.reshape(-1, 1) - left_mask
            gini = self.secure_gini(left_mask, right_mask, n_samples)
            g, t = _min_with_index(gini, thresholds[i])
            each_best_gini.append(g.view(-1))
            each_best_threshold.append(t.view(-1))

        each_best_threshold_matrix = ReplicatedSecretSharing.cat(each_best_threshold, dim=0)
        each_best_gini_matrix = ReplicatedSecretSharing.cat(each_best_gini, dim=0)
        _, best_m, best_t = _min_with_index_threshold(each_best_gini_matrix, self.num_feature,
                                                      each_best_threshold_matrix)

        return best_m, best_t

    # 递归构建树
    def secure_build_tree(self, x: ReplicatedSecretSharing, thresholds,
                          weight: ReplicatedSecretSharing, idx=0):
        """
        if idx < 2 ** (self.depth - 1) - 1:
            # 找到最佳分裂
            feature, threshold = self.secure_best_split(x, thresholds, weight)

            feature.party = x.party
            threshold.party = x.party
            self.tree[idx].feature = feature
            self.tree[idx].threshold = threshold

            # 递归构建子树
            feature.dtype = 'int'
            le = (ObliviousSelect.selection(x, feature)) <= threshold
            le = le.squeeze()

            left_weight = weight * le
            right_weight = weight - left_weight

            print(f" the {idx}-node has been completed!")

            self.secure_build_tree(x, thresholds, left_weight, 2 * idx + 1)
            self.secure_build_tree(x, thresholds, right_weight, 2 * idx + 2)
        elif idx < 2 ** self.depth - 1:
            # 最多的类别作为分类结果
            y_sum = weight.view(1, -1) @ self.ny
            y_sum = y_sum.squeeze(0)
            labels = thresholds[-1].view(-1)
            _, y = _min_with_index(-y_sum, labels)
            y.party = x.party
            self.tree[idx].classification = y
            print(f" the {idx}-leaf has been completed!")
        """
        # 使用栈来模拟递归调用
        stack = [(0, weight)]  # 存储（节点索引，当前权重）

        while stack:
            st = time.time()
            idx, current_weight = stack.pop()

            if idx < 2 ** (self.depth - 1) - 1:
                # 找到最佳分裂
                feature, threshold = self.secure_best_split(x, thresholds, current_weight)

                feature.party = x.party
                threshold.party = x.party
                self.tree[idx].feature = feature
                self.tree[idx].threshold = threshold

                # 处理分裂
                feature.dtype = 'int'
                le = (ObliviousSelect.selection(x, feature)) <= threshold
                le = le.squeeze()

                left_weight = current_weight * le
                right_weight = current_weight - left_weight

                MAC_BUFFER.check()
                if x.party.party_id == 0:
                    print(f" the {idx}-node has been completed!")

                # 将子树的任务压入栈
                stack.append((2 * idx + 2, right_weight))
                stack.append((2 * idx + 1, left_weight))

            elif idx < 2 ** self.depth - 1:
                # 最多的类别作为分类结果
                y_sum = current_weight.view(1, -1) @ self.ny
                y_sum = y_sum.squeeze(0)
                labels = thresholds[-1].view(-1)
                _, y = _min_with_index(-y_sum, labels)
                y.party = x.party
                self.tree[idx].classification = y
                MAC_BUFFER.check()
                if x.party.party_id == 0:
                    print(f" the {idx}-leaf has been completed!")
            
            if x.party.party_id == 0:
                print(f"Time consuming of the {idx}: {time.time() - st}")

    # 拟合模型
    def secure_fit(self, x: ReplicatedSecretSharing, ny: ReplicatedSecretSharing, thresholds,
                   weight: ReplicatedSecretSharing, num_feature: ReplicatedSecretSharing):
        self.ny = ny
        self.num_feature = num_feature
        self.secure_build_tree(x, thresholds, weight)
        # MAC_BUFFER.check()

    # 预测
    def predict(self, x, idx=0):
        if idx < 2 ** (self.depth - 1) - 1:
            if x[self.tree[idx].feature.int()] <= self.tree[idx].threshold:
                idx = 2 * idx + 1
            else:
                idx = 2 * idx + 2
            return self.predict(x, idx)
        else:
            return self.tree[idx].classification


def _min_with_index(x: ReplicatedSecretSharing, indices: ReplicatedSecretSharing, dim=0):
    """
    获取最小值及分类
    :param x: 每类元素的个数
    :param indices: 分类
    :param dim:
    :return:
        :param x: 最小值
        :param indices: 最小值对应分类
    """
    """
    def min_(inputs, indices):
        # 初始化索引
        if inputs.shape[0] == 1:
            return inputs, indices
        if inputs.shape[0] % 2 == 1:
            inputs_ = inputs[-1:]
            inputs = ReplicatedSecretSharing.cat([inputs, inputs_], 0)
            indices_ = indices[-1:]
            indices = ReplicatedSecretSharing.cat([indices, indices_], 0)
        inputs_0 = inputs[0::2]
        inputs_1 = inputs[1::2]
        indices_0 = indices[0::2]
        indices_1 = indices[1::2]

        share_table, mac_key, smac_table = inputs.party.get_param(MACKey, inputs_0.shape[0])
        share_table = ReplicatedSecretSharing.stack([inputs_0 - inputs_1, indices_0 - indices_1], dim=-1)
        smac_table = mul_with_out_trunc(share_table, mac_key)

        # min_values 相当于 (inputs_0 < inputs_1) * (inputs_0 - inputs_1) + inputs_1，min_indices同理
        (min_values, min_indices) = MSBWithOS.msb_without_mac_check(inputs_0 - inputs_1,
                                                                    [share_table, smac_table, mac_key])
        min_values = min_values + inputs_1
        min_indices = min_indices + indices_1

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
    """
    if dim is None:
        x = x.flatten()
        indices = indices.flatten()
    else:
        x = x.transpose(dim, 0)
        indices = indices.transpose(dim, 0)

    # 初始化
    while x.shape[0] > 1:
        # 如果元素数量是奇数，则补充最后一个元素
        if x.shape[0] % 2 == 1:
            x_ = x[-1:]
            x = ReplicatedSecretSharing.cat([x, x_], 0)
            indices_ = indices[-1:]
            indices = ReplicatedSecretSharing.cat([indices, indices_], 0)

        # 二分
        inputs_0 = x[0::2]
        inputs_1 = x[1::2]
        indices_0 = indices[0::2]
        indices_1 = indices[1::2]

        # 计算MAC表
        share_table, mac_key, smac_table = inputs_0.party.get_param(MACKey, inputs_0.shape[0])
        share_table = ReplicatedSecretSharing.stack([inputs_0 - inputs_1, indices_0 - indices_1], dim=-1)
        smac_table = mul_with_out_trunc(share_table, mac_key)

        # 获取最小值和对应的索引
        (min_values, min_indices) = MSBWithOS.msb_without_mac_check(inputs_0 - inputs_1,
                                                                    [share_table, smac_table, mac_key])
        min_values = min_values + inputs_1
        min_indices = min_indices + indices_1

        x = min_values
        indices = min_indices

    # 需要适当调整最后的转置和索引选择以匹配原始维度
    return x.transpose(dim, 0).squeeze(-1), indices.transpose(dim, 0).squeeze(-1)

def _min_with_index_threshold(x: ReplicatedSecretSharing, indices: ReplicatedSecretSharing, thresholds, dim=0):
    """
    def min_(inputs, indices, thresholds):
        # 初始化索引
        if inputs.shape[0] == 1:
            return inputs, indices, thresholds
        if inputs.shape[0] % 2 == 1:
            inputs_ = inputs[-1:]
            inputs = ReplicatedSecretSharing.cat([inputs, inputs_], 0)
            indices_ = indices[-1:]
            indices = ReplicatedSecretSharing.cat([indices, indices_], 0)
            thresholds_ = thresholds[-1:]
            thresholds = ReplicatedSecretSharing.cat([thresholds, thresholds_], 0)

        inputs_0 = inputs[0::2]
        inputs_1 = inputs[1::2]
        indices_0 = indices[0::2]
        indices_1 = indices[1::2]
        thresholds_0 = thresholds[0::2]
        thresholds_1 = thresholds[1::2]

        share_table, mac_key, smac_table = inputs.party.get_param(MACKey, inputs_0.shape[0])

        ori_dtype = indices_1.dtype
        indices_1.dtype = inputs_1.dtype
        indices_0.dtype = inputs_0.dtype

        share_table = ReplicatedSecretSharing.stack([inputs_0 - inputs_1, indices_0 - indices_1, thresholds_0 - thresholds_1], dim=-1)
        smac_table = mul_with_out_trunc(share_table, mac_key)

        (min_values, min_indices, min_thresholds) = MSBWithOS.msb_without_mac_check(inputs_0 - inputs_1, [share_table, smac_table, mac_key])

        indices_1.dtype = ori_dtype
        indices_0.dtype = ori_dtype

        min_values = min_values + inputs_1
        min_indices = min_indices + indices_1
        min_thresholds = min_thresholds + thresholds_1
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
    """
    if dim is None:
        x = x.flatten()
        indices = indices.flatten()
        thresholds = thresholds.flatten()
    else:
        x = x.transpose(dim, 0)
        indices = indices.transpose(dim, 0)
        thresholds = thresholds.transpose(dim, 0)

    # 初始化
    while x.shape[0] > 1:
        # 如果元素数量是奇数，则补充最后一个元素
        if x.shape[0] % 2 == 1:
            x_ = x[-1:]
            x = ReplicatedSecretSharing.cat([x, x_], 0)
            indices_ = indices[-1:]
            indices = ReplicatedSecretSharing.cat([indices, indices_], 0)
            thresholds_ = thresholds[-1:]
            thresholds = ReplicatedSecretSharing.cat([thresholds, thresholds_], 0)

        # 每次将数组分成两部分
        inputs_0 = x[0::2]
        inputs_1 = x[1::2]
        indices_0 = indices[0::2]
        indices_1 = indices[1::2]
        thresholds_0 = thresholds[0::2]
        thresholds_1 = thresholds[1::2]

        # 计算MAC表
        share_table, mac_key, smac_table = inputs_0.party.get_param(MACKey, inputs_0.shape[0])

        ori_dtype = indices_1.dtype
        indices_1.dtype = inputs_1.dtype
        indices_0.dtype = inputs_0.dtype

        share_table = ReplicatedSecretSharing.stack(
            [inputs_0 - inputs_1, indices_0 - indices_1, thresholds_0 - thresholds_1], dim=-1)
        smac_table = mul_with_out_trunc(share_table, mac_key)

        # 获取最小值、最小索引和最小阈值
        (min_values, min_indices, min_thresholds) = MSBWithOS.msb_without_mac_check(inputs_0 - inputs_1,
                                                                                    [share_table, smac_table, mac_key])

        indices_1.dtype = ori_dtype
        indices_0.dtype = ori_dtype

        # 更新值
        min_values = min_values + inputs_1
        min_indices = min_indices + indices_1
        min_thresholds = min_thresholds + thresholds_1

        # 更新x, indices 和 thresholds
        x = min_values
        indices = min_indices
        thresholds = min_thresholds

    # 最终结果
    return x.transpose(dim, 0).squeeze(-1), indices.transpose(dim, 0).squeeze(-1), thresholds.transpose(dim, 0).squeeze(
        -1)
