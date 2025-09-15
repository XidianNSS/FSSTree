import numpy as np
from sklearn.tree._classes import DecisionTreeClassifier

from NssMPC import ReplicatedSecretSharing
from NssMPC.crypto.primitives.oblivious_transfer.oblivious_select_dpf import ObliviousSelect
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import *

from NssMPC.config import *
from NssMPC.common.ring.ring_tensor import RingTensor
import torch.nn.functional

from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb import secure_ge_msb


class MosTree(object):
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
        # l, r, v, t, c = self.tree[0][0], self.tree[1][0], self.tree[2][0], self.tree[3][0], self.tree[4][0]
        l, r, t, c, v = self.tree[0][0], self.tree[0][1], self.tree[0][2], self.tree[0][3], self.tree[0][4:]
        l = l.unsqueeze(0)
        r = r.unsqueeze(0)
        t = t.unsqueeze(0)
        c = c.unsqueeze(0)
        v = v.unsqueeze(0)
        tree_selected = ReplicatedSecretSharing.empty_like(self.tree, self.party)
        m_tree_selected = ReplicatedSecretSharing.empty_like(self.mac_tree, self.party)
        for i in range(self.depth):
            # print(open(v))
            # print(v.shape)
            # x_v = self.party.os_dpf.selection(x, v)
            # x_v = ReplicatedSecretSharing.zeros(x.shape[0], x.item[0].dtype,
            #                                     x.item[0].scale, self.party)
            x_v = (x * v).sum(dim=1)
            # b = self.party.os_cmp.msb(x_v - t)
            # b = compare_threshold(self.party.party_id, x_v, t, i)
            b = secure_ge_msb(x_v, t)
            idx = r + b * (l - r)
            # t_and_m = self.party.os_dpf.selection(self.tree.cat(self.mac_tree), idx)
            # tree_s = t_and_m[:5]
            # m_tree_s = t_and_m[5:]

            t_and_m = ObliviousSelect.selection(self.tree.cat([self.tree.T, self.mac_tree.T]), idx)
            tree_s = t_and_m[:t_and_m.shape[0] // 2].T
            m_tree_s = t_and_m[t_and_m.shape[0] // 2:].T

            # print(tree_s.shape, m_tree_s.shape)
            # l, r, v, t, c = tree_s[0], tree_s[1], tree_s[2], tree_s[3], tree_s[4]
            l, r, t, c, v = tree_s[:, 0], tree_s[:, 1], tree_s[:, 2], tree_s[:, 3], tree_s[:, 4:]
            # print(l.shape, r.shape, v.shape, t.shape, c.shape)
            if i == 0:
                tree_selected = tree_s.flatten()
                m_tree_selected = m_tree_s.flatten()
            else:
                # print(tree_selected.shape, tree_s.shape)
                tree_selected = tree_selected.cat([tree_selected, tree_s.flatten()])
                m_tree_selected = m_tree_selected.cat([m_tree_selected, m_tree_s.flatten()])

        # mac_check(tree_selected, m_tree_selected, self.mac_key)
        return recon(c, 1)


# def encode(clf):
#     depth = clf.get_depth()
#     l = clf.tree_.children_left
#     r = clf.tree_.children_right
#     v = clf.tree_.feature
#     t = clf.tree_.threshold
#     value = clf.tree_.value
#
#     idx = np.arange(len(l))
#     l_list = np.where(l == -1, idx, l).tolist()
#     r_list = np.where(l == -1, idx, r).tolist()
#     t_list = t.tolist()
#     v_list = v.tolist()
#
#     max_indices = value.argmax(axis=2).flatten()
#     c_list = np.where(v < 0, max_indices, -1).tolist()
#
#     tree = RingTensor.convert_to_ring(
#         torch.tensor([l_list, r_list, v_list, t_list, c_list], dtype=data_type, device=DEVICE))
#
#     return depth, tree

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


def compare_threshold(party_id, x, t, val):
    return compare_ss(party_id, t, x, val)


def compare_ss(party_id, x, y, val):
    neg_y = neg_ss(party_id, y)

    gt = and_ss(x, neg_y)
    check_and_ss(party_id, x, y, gt)

    gt_test = and_ss(x, y)

    check_and_ss(party_id, x, y, gt_test)

    x_xor_y = x ^ y

    eq = neg_ss(party_id, x_xor_y)

    ret = compare_process(party_id, gt, eq, BIT_LEN, val, 0)

    return ret


def neg_ss(party_id, x: ReplicatedSecretSharing):
    ret = x.clone()
    if x.party.party_id == 1:
        return ret
    if x.party.party_id == 2:
        ret.item[1] = ~ret.item[1]
    else:
        ret.item[0] = ~ret.item[0]
    return ret


def and_ss(x, y):
    t_i = \
        x.item[0].tensor & y.item[0].tensor ^ \
        x.item[0].tensor & y.item[1].tensor ^ \
        x.item[1].tensor & y.item[0].tensor
    t_i = RingTensor(t_i, x.item[0].dtype,
                     x.item[0].scale, x.device)

    r = rand_like(x, x.party)

    z_i = t_i ^ r.item[0] ^ r.item[1]

    # send z_i to P_{i-1}
    x.party.send((x.party.party_id + 2) % 3, z_i)
    # receive z_{i+1} from P_{i-1}
    z_i_1 = x.party.receive((x.party.party_id + 1) % 3)

    res = ReplicatedSecretSharing([z_i, z_i_1], x.party)

    return res


def check_and_ss(party_id, x, y, z):
    a = ReplicatedSecretSharing.zeros_like(x, x.party)
    b = ReplicatedSecretSharing.zeros_like(y, y.party)
    c = ReplicatedSecretSharing.zeros_like(z, z.party)

    e = x ^ y
    f = y ^ b
    e_open = open_without_error(e)
    f_open = open_without_error(f)

    ef = e_open.tensor & f_open.tensor

    fa_0 = f_open.tensor & a.item[0].tensor
    fa_1 = f_open.tensor & a.item[1].tensor

    eb_0 = e_open.tensor & b.item[0].tensor
    eb_1 = e_open.tensor & b.item[1].tensor

    if x.party.party_id == 0:
        rec_0 = ef ^ fa_0 ^ eb_0 ^ z.item[0].tensor ^ c.item[0].tensor
        rec_1 = fa_1 ^ eb_1 ^ z.item[1].tensor ^ c.item[1].tensor
    elif x.party.party_id == 1:
        rec_0 = fa_0 ^ eb_0 ^ z.item[0].tensor ^ c.item[0].tensor
        rec_1 = ef ^ fa_1 ^ eb_1 ^ z.item[1].tensor ^ c.item[1].tensor
    else:
        rec_0 = fa_0 ^ eb_0 ^ z.item[0].tensor ^ c.item[0].tensor
        rec_1 = fa_1 ^ eb_1 ^ z.item[1].tensor ^ c.item[1].tensor

    rec = ReplicatedSecretSharing([RingTensor(rec_0, x.item[0].dtype,
                                              x.item[0].scale, x.device),
                                   RingTensor(rec_1, x.item[0].dtype,
                                              x.item[0].scale, x.device)],
                                  x.party)
    w_open = open_without_error(rec)
    res = (w_open.tensor == 0) + 0
    # if res.flatten().sum() != rec.numel():
    #     # raise ValueError("The two parties' calculations do not agree, and there may be a malicious party involved!")
    #     print("The two parties' calculations do not agree, and there may be a malicious party involved!")


def open_without_error(x):
    """
    Open an RSS sharing <x> to each party

    :param x: an RSS sharing <x>
    :return: the restore value of <x>
    """

    # send x0 to P_{i+1}
    x.party.send((x.party.party_id + 1) % 3, x.item[0])
    # receive x2 from P_{i+1}
    x_2_0 = x.party.receive((x.party.party_id + 2) % 3)
    # send x1 to P_{i-1}
    x.party.send((x.party.party_id + 2) % 3, x.item[1])
    # receive x2 from P_{i-1}
    x_2_1 = x.party.receive((x.party.party_id + 1) % 3)

    cmp = x_2_0 - x_2_1
    # print(cmp)
    cmp = cmp.tensor.flatten().sum(axis=0)
    # if cmp != 0:
    #     print("The two parties' calculations do not agree, and there may be a malicious party involved!")

    return x.item[0] + x.item[1] + x_2_0


def compare_process(party_id, gt: ReplicatedSecretSharing, eq: ReplicatedSecretSharing, size, val, incr):
    ret = ReplicatedSecretSharing.zeros_like(gt, gt.party)

    if party_id == 0:
        temp = ReplicatedSecretSharing([RingTensor.convert_to_ring(1), RingTensor.convert_to_ring(0)], gt.party)
    elif party_id == 1:
        temp = ReplicatedSecretSharing([RingTensor.convert_to_ring(0), RingTensor.convert_to_ring(1)], gt.party)
    else:
        temp = ReplicatedSecretSharing([RingTensor.convert_to_ring(0), RingTensor.convert_to_ring(0)], gt.party)

    gt_temp = ReplicatedSecretSharing.zeros_like(gt, gt.party)
    eq_temp = ReplicatedSecretSharing.zeros_like(eq, eq.party)

    eq_temp1 = eq >> 1
    eq_temp2 = and_ss(eq, eq_temp1)

    check_and_ss(party_id, eq, eq_temp1, eq_temp2)

    gt_temp2 = and_ss(gt, eq_temp1)
    check_and_ss(party_id, gt, eq_temp1, gt_temp2)

    gt_temp1 = gt >> 1
    gt_temp3 = gt_temp1 ^ gt_temp2

    for i in range(size // 2):
        c = temp << (2 * i)
        g = and_ss(c, gt_temp3)
        check_and_ss(party_id, c, gt_temp3, g)
        gc = g >> (2 * i - i)
        gt_temp ^= gc

        e = and_ss(c, eq_temp2)
        check_and_ss(party_id, c, eq_temp2, e)
        ec = e >> (2 * i - i)
        eq_temp ^= ec

    ret.item[0] ^= gt_temp.item[0]
    ret.item[1] ^= eq_temp.item[0]
    if size == 2:
        return ret
    acumu = size + 2 + incr
    return compare_process(party_id, gt_temp, eq_temp, size // 2, val, acumu)
