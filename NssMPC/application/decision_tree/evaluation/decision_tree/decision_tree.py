import numpy as np
import torch.nn.functional
from sklearn.tree._classes import DecisionTreeClassifier

from NssMPC import ReplicatedSecretSharing
from NssMPC.config import data_type, DEVICE
from NssMPC.crypto.primitives.oblivious_transfer.oblivious_select_dpf import ObliviousSelect
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import *
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb_with_os import MSBWithOS


class DecisionTree(object):
    def __init__(self, party=None):
        self.tree = None
        self.mac_tree = None
        self.mac_key = None
        self.depth = 0
        self.party = party

    def setup(self, *param):
        """
        MO: Party0, FO: Party1, CP: Party2
        :param param:
        :return:
        """
        assert len(param) in [0, 1]
        party = self.party
        if len(param) == 1 and isinstance(*param, DecisionTreeClassifier):
            assert party.party_id == 0
            self.depth, tree = encode(*param)
            self.tree = share(tree, party)

            self.party.send(1, self.depth)
            self.party.send(2, self.depth)

            self.party.receive(1)
            self.party.receive(2)
        else:
            assert party.party_id in (1, 2)
            self.tree = receive_share_from(input_id=0, party=party)
            self.depth = party.receive(0)
            self.party.send(0, 0)

        alpha = ReplicatedSecretSharing.random([1], party).squeeze()
        mac_tree = mul_with_out_trunc(self.tree, alpha)
        mac_check(self.tree, mac_tree, alpha)
        self.mac_tree = mac_tree
        self.mac_key = alpha

    def evaluation(self, x):
        l, r, t, c, v = self.tree[0][0], self.tree[0][1], self.tree[0][2], self.tree[0][3], self.tree[0][4:]
        l = l.unsqueeze(0)
        r = r.unsqueeze(0)
        t = t.unsqueeze(0)
        c = c.unsqueeze(0)
        v = v.unsqueeze(0)
        mac_l, mac_r = self.mac_tree[0][0], self.mac_tree[0][1]
        mac_l = mac_l.unsqueeze(0)
        mac_r = mac_r.unsqueeze(0)
        selected = 0
        mac_selected = 0
        for i in range(self.depth):
            x_v = (x * v).sum(dim=1)
            left = l.cat([l, mac_l]).reshape(-1, 1)
            right = r.cat([r, mac_r]).reshape(-1, 1)

            share_table = left.cat([left, right], dim=1)

            chosen, mac_chosen = MSBWithOS.compare_select(x_v, t, share_table)
            t_and_m = ObliviousSelect.selection(self.tree.cat([self.tree.T, self.mac_tree.T]), chosen)

            tree_s = t_and_m[:t_and_m.shape[0] // 2].T
            m_tree_s = t_and_m[t_and_m.shape[0] // 2:].T

            l, r, t, c, v = tree_s[:, 0], tree_s[:, 1], tree_s[:, 2], tree_s[:, 3], tree_s[:, 4:]
            mac_l, mac_r = m_tree_s[:, 0], m_tree_s[:, 1]
            if i == 0:
                selected = tree_s.cat([tree_s.flatten(), chosen.flatten()])
                mac_selected = m_tree_s.cat([m_tree_s.flatten(), mac_chosen.flatten()])
            else:
                selected = selected.cat([selected, tree_s.cat([tree_s.flatten(), chosen.flatten()])])
                mac_selected = mac_selected.cat([mac_selected, m_tree_s.cat([m_tree_s.flatten(), mac_chosen.flatten()])])

        mac_check(selected, mac_selected, self.mac_key)
        return recon(c, 1)


def encode(clf):
    depth = clf.get_depth()
    l = clf.tree_.children_left
    r = clf.tree_.children_right
    v = clf.tree_.feature
    t = clf.tree_.threshold
    value = clf.tree_.value

    idx = np.arange(len(l))
    # 叶子节点的左右l,r指向自身，选择的特征v为随机值（此处设为0）
    l_list = np.where(l == -1, idx, l).tolist()
    r_list = np.where(l == -1, idx, r).tolist()
    t_list = t.tolist()
    v_list = np.where(v < 0, 0, v).tolist()

    max_indices = value.argmax(axis=2).flatten()
    c_list = np.where(v < 0, max_indices, -1).tolist()

    v_torch = torch.tensor(v_list, dtype=data_type, device=DEVICE)
    v_onehot = torch.nn.functional.one_hot(v_torch.to(torch.int64), num_classes=clf.tree_.n_features).to(data_type)

    tree = RingTensor.convert_to_ring(
        torch.cat((torch.tensor([l_list, r_list, t_list, c_list], dtype=data_type, device=DEVICE).T, v_onehot), dim=1))

    return depth, tree

# def encode_fixed_depth(depth):
#     nodes = 25 * depth
#     l = torch.ones(nodes, dtype=data_type, device=DEVICE) * -1
#     r = torch.ones(nodes, dtype=data_type, device=DEVICE) * -1
#     t = torch.ones(nodes, dtype=data_type, device=DEVICE) * -1
#     c = torch.ones(nodes, dtype=data_type, device=DEVICE)
#     v = torch.ones(nodes, dtype=data_type, device=DEVICE)

# 以下为参照UC的实现方案
#     def setup(self, *param):
#         """
#         MO: Party0, FO: Party1, CP: Party2
#         :param param:
#         :return:
#         """
#         assert len(param) in [0, 1]
#         party = self.party
#         if len(param) == 1 and isinstance(*param, DecisionTreeClassifier):
#             assert party.party_id == 0
#             self.depth, tree, id1, k1 = encode(*param)
#             self.tree = share(tree, party)
#             self.id = share(id1, party)
#             self.k = share(k1, party)
#
#             self.party.send_torch_tensor_to(1, torch.tensor(self.depth))
#             self.party.send_torch_tensor_to(2, torch.tensor(self.depth))
#
#             self.party.receive_torch_tensor_from(1)
#             self.party.receive_torch_tensor_from(2)
#         else:
#             assert party.party_id in (1, 2)
#             self.tree = receive_share_from(input_id=0, party=party)
#             self.id = receive_share_from(input_id=0, party=party)
#             self.k = receive_share_from(input_id=0, party=party)
#             self.depth = party.receive_torch_tensor_from(0).item()
#             self.party.send_torch_tensor_to(0, torch.tensor(0))
#
#         alpha = rand_with_prg(1, party)
#         mac_tree = mul_semi_honest(self.tree, alpha)
#         mac_check(self.tree, mac_tree, alpha)
#         self.mac_tree = mac_tree
#         self.mac_key = alpha
#
#     def evaluation(self, x):
#         # tree_selected = ReplicatedSecretSharing.empty_like(self.tree, self.party)
#         # m_tree_selected = ReplicatedSecretSharing.empty_like(self.mac_tree, self.party)
#         # id_selected = 0
#         # mac_id_selected = 0
#
#         selected = 0
#         selected_mac = 0
#
#         y = ReplicatedSecretSharing.zeros(x.shape[0], dtype=x.replicated_shared_tensor[0].dtype,
#                                           scale=x.replicated_shared_tensor[0].scale, party=self.party)
#         id = self.id
#         k = self.k
#         for i in range(self.depth):
#             x_v = self.party.os_dpf.selection(x, k)
#             if x_v.shape[1] != 1:
#                 x_v = ReplicatedSecretSharing.diagonal(x_v)
#             p_and_mac = self.party.os_dpf.selection(self.tree.cat(self.mac_tree), id)
#             p = p_and_mac[:6]
#             mac_p = p_and_mac[6:]
#
#             l, r, v, l_j, r_j, t = p[0], p[1], p[2], p[3], p[4], p[5]
#             mac_l, mac_r, mac_v, mac_l_j, mac_r_j, mac_t = mac_p[0], mac_p[1], mac_p[2], mac_p[3], mac_p[4], mac_p[5]
#             y = y + v
#             if i == self.depth - 1:
#                 break
#             left = l.cat(l_j)
#             right = r.cat(r_j)
#             mac_left = mac_l.cat(mac_l_j)
#             mac_right = mac_r.cat(mac_r_j)
#             all_left = left.cat(mac_left).view(-1, 1)
#             all_right = right.cat(mac_right).view(-1, 1)
#             share_table = all_left.cat(all_right, dim=1).view(2, 2, -1, 2)
#             chosen, mac_chosen = self.party.os_cmp.compare_select(x_v, t, share_table)
#             id = chosen[:, 0]
#             k = chosen[:, 1]
#             if i == 0:
#                 # tree_selected = p
#                 # m_tree_selected = mac_p
#                 # id_selected = chosen
#                 # mac_id_selected = mac_chosen
#                 selected = p.flatten().cat(chosen.flatten())
#                 selected_mac = mac_p.flatten().cat(mac_chosen.flatten())
#             else:
#                 # tree_selected = tree_selected.cat(p)
#                 # m_tree_selected = m_tree_selected.cat(mac_p)
#                 # id_selected = id_selected.cat(chosen)
#                 # mac_id_selected = mac_id_selected.cat(mac_chosen)
#                 selected = selected.cat(p.flatten().cat(chosen.flatten()))
#                 selected_mac = selected_mac.cat(mac_p.flatten().cat(mac_chosen.flatten()))
#         # mac_check(tree_selected, m_tree_selected, self.mac_key)
#         # mac_check(id_selected, mac_id_selected, self.mac_key)
#         mac_check(selected, selected_mac, self.mac_key)
#         return recon(y, 1)
#
#
# def encode(clf):
#     depth = clf.get_depth()
#     l = clf.tree_.children_left
#     r = clf.tree_.children_right
#     f = clf.tree_.feature
#     t = clf.tree_.threshold
#     value = clf.tree_.value
#
#     dummy_node = len(l)
#     l_np = np.where(l == -1, dummy_node, l)
#     l_np = np.append(l_np, dummy_node)
#     l_list = l_np.tolist()
#
#     r_np = np.where(l == -1, dummy_node, r)
#     r_np = np.append(r_np, dummy_node)
#     r_list = r_np.tolist()
#
#     feature_num = clf.tree_.n_features
#     l_j_dummy = random.randint(0, feature_num - 1)
#     f_l = np.where(f < 0, l_j_dummy, f)
#     f_l = np.append(f_l, l_j_dummy)
#     l_j_list = [f_l[i] for i in l_np]
#
#     r_j_dummy = random.randint(0, feature_num - 1)
#     f_r = np.where(f < 0, r_j_dummy, f)
#     f_r = np.append(f_r, r_j_dummy)
#     r_j_list = [f_r[i] for i in r_np]
#
#     max_indices = value.argmax(axis=2).flatten()
#     v_np = np.where(f < 0, max_indices, 0)
#     v_np = np.append(v_np, 0)
#     v_list = v_np.tolist()
#
#     t_np = np.append(t, -1)
#     t_list = t_np.tolist()
#
#     id1 = RingTensor.convert_to_ring(0)
#     k1 = RingTensor.convert_to_ring(f[0].item())
#
#     tree = RingTensor.convert_to_ring(
#         torch.tensor([l_list, r_list, v_list, l_j_list, r_j_list, t_list], dtype=data_type, device=DEVICE))
#
#     return depth, tree, id1, k1
