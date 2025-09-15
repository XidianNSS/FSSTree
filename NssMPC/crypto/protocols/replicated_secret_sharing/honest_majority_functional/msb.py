from NssMPC import RingTensor
from NssMPC.config import BIT_LEN


def secure_ge_msb(x, y):
    return compare_ss(x.party.party_id, x, y, 0)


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


def neg_ss(party_id, x):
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
    t_i = RingTensor(t_i, x.item[0].dtype, x.device)

    from NssMPC import ReplicatedSecretSharing
    r = ReplicatedSecretSharing.rand_like(x, x.party)

    z_i = t_i ^ r.item[0] ^ r.item[1]

    # send z_i to P_{i-1}
    x.party.send((x.party.party_id + 2) % 3, z_i)
    # receive z_{i+1} from P_{i-1}
    z_i_1 = x.party.receive((x.party.party_id + 1) % 3)

    res = ReplicatedSecretSharing([z_i, z_i_1], x.party)

    return res


def check_and_ss(party_id, x, y, z):
    from NssMPC import ReplicatedSecretSharing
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

    rec = ReplicatedSecretSharing([RingTensor(rec_0, x.item[0].dtype, x.device),
                                   RingTensor(rec_1, x.item[0].dtype, x.device)],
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


def compare_process(party_id, gt, eq, size, val, incr):
    from NssMPC import ReplicatedSecretSharing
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
