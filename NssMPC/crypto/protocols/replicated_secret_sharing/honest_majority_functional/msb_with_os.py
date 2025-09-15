#  This file is part of the NssMPClib project.
#  Copyright (c) 2024 XDU NSS lab,
#  Licensed under the MIT license. See LICENSE in the project root for license information.

"""
The implementation is based on the work of `Fu J, Cheng K, Xia Y, et al. Private decision tree evaluation with malicious security via function secret sharing 2024: 310-330`.
For reference, see the `paper <https://link.springer.com/chapter/10.1007/978-3-031-70890-9_16>`_.
"""
from NssMPC import RingTensor
from NssMPC.common.utils.common_utils import list_rotate
from NssMPC.config import DEVICE
from NssMPC.config.runtime import MAC_BUFFER
from NssMPC.crypto.aux_parameter import SigmaDICFKey
from NssMPC.crypto.aux_parameter.function_secret_sharing_keys.vsigma_key import VSigmaKey
from NssMPC.crypto.aux_parameter.select_keys.vos_key import VOSKey
from NssMPC.crypto.primitives.function_secret_sharing.vdpf import VDPF
from NssMPC.crypto.primitives.function_secret_sharing.vsigma import VSigma

from NssMPC.crypto.protocols.arithmetic_secret_sharing.semi_honest_functional import b2a
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import mac_check, \
    recon, check_is_all_element_equal, MACKey


class MSBWithOS(object):
    @staticmethod
    def msb_without_mac_check(x, table=None):
        shape = x.shape
        x = x.reshape(-1, 1)
        num = x.shape[0]
        party = x.party

        self_rdx0, _, _ = party.get_param(f'VSigmaKey_{party.party_id}_0', num)
        self_rdx1, _, _ = party.get_param(f'VSigmaKey_{party.party_id}_1', num)
        next_party = party.virtual_party_with_next
        pre_party = party.virtual_party_with_previous
        key_from_next = next_party.get_param(VSigmaKey, num)
        key_from_previous = pre_party.get_param(VSigmaKey, num)
        rdx1, k1, c1 = key_from_previous
        rdx0, k0, c0 = key_from_next

        # from NssMPC.crypto.primitives import SigmaDICF
        # self_k0 = party.get_param(f'SigmaDICFKey_{party.party_id}_0', num)
        # self_rdx0 = self_k0.r_in
        # self_k1 = party.get_param(f'SigmaDICFKey_{party.party_id}_1', num)
        # self_rdx1 = self_k1.r_in
        # next_party = party.virtual_party_with_next
        # pre_party = party.virtual_party_with_previous
        # key_from_next = next_party.get_param(SigmaDICFKey, num)
        # key_from_previous = pre_party.get_param(SigmaDICFKey, num)
        # k1 = key_from_previous
        # rdx1 = k1.r_in
        # k0 = key_from_next
        # rdx0 = k0.r_in

        from NssMPC.crypto.primitives import ReplicatedSecretSharing
        rdx_list = [ReplicatedSecretSharing([self_rdx0.item, self_rdx1.item], party).reshape(-1, 1),
                    ReplicatedSecretSharing([RingTensor.convert_to_ring(0), rdx1.item], party).reshape(-1, 1),
                    ReplicatedSecretSharing([rdx0.item, RingTensor.convert_to_ring(0)], party).reshape(-1, 1)
                    ]

        # rdx_list = [ReplicatedSecretSharing([self_rdx0, self_rdx1], party).reshape(-1, 1),
        #             ReplicatedSecretSharing([RingTensor.convert_to_ring(0), rdx1], party).reshape(-1, 1),
        #             ReplicatedSecretSharing([rdx0, RingTensor.convert_to_ring(0)], party).reshape(-1, 1)
        #             ]

        rdx_list = list_rotate(rdx_list, party.party_id)

        delta0 = x + rdx_list[0]
        delta1 = x + rdx_list[1]
        delta2 = x + rdx_list[2]

        dt1_list = []
        dt2_list = []

        dt1_list.append(recon(delta1, 0))
        dt2_list.append(recon(delta2, 0))

        dt1_list.append(recon(delta2, 1))
        dt2_list.append(recon(delta0, 1))

        dt1_list.append(recon(delta0, 2))
        dt2_list.append(recon(delta1, 2))

        dt1 = dt1_list[party.party_id]
        dt2 = dt2_list[party.party_id]

        v1, pi1 = VSigma.eval(dt1, (k1.to(DEVICE), c1.to(DEVICE)), 0)
        v2, pi2 = VSigma.eval(dt2, (k0.to(DEVICE), c0.to(DEVICE)), 1)

        # v1 = SigmaDICF.eval(dt1, k1.to(DEVICE), 0)
        # v2 = SigmaDICF.eval(dt2, k0.to(DEVICE), 1)
        # v2 = (v2 - 1) * -1  # 用SigmaDICF记得反一下

        if party.party_id == 0:
            v1_a = b2a(v1, party.virtual_party_with_previous)
            v2_a = b2a(v2, party.virtual_party_with_next)
        elif party.party_id == 1:
            v1_a = b2a(v1, party.virtual_party_with_previous)
            v2_a = b2a(v2, party.virtual_party_with_next)
        elif party.party_id == 2:
            v2_a = b2a(v2, party.virtual_party_with_next)
            v1_a = b2a(v1, party.virtual_party_with_previous)
        else:
            raise Exception("Party id error!")
        if table is None:
            share_table, mac_key, smac_table = x.party.get_param(MACKey, num)
        else:
            share_table = table[0]
            smac_table = table[1]
            mac_key = table[2]
        # v1_a_1 = v1_a
        # v1_a_0 = RingTensor.convert_to_ring(1) - v1_a_1
        # v1_a = v1_a.__class__.cat([v1_a_0, v1_a_1], dim=-1)
        # v2_a_1 = v2_a
        # v2_a_0 = RingTensor.convert_to_ring(1) - v2_a_1
        # v2_a = v1_a.__class__.cat([v2_a_0, v2_a_1], dim=-1)

        # v1 = (share_table.item[0] * v1_a.item).sum(-1)
        # v2 = (share_table.item[1] * v2_a.item).sum(-1)
        v1 = RingTensor.mul(share_table.item[0], v1_a.item)
        v2 = RingTensor.mul(share_table.item[1], v2_a.item)
        v1.dtype = x.dtype
        v2.dtype = x.dtype

        # mac_v1 = (RingTensor.mul(smac_table.item[0], v1_a.item)).sum((-1))
        # mac_v2 = (RingTensor.mul(smac_table.item[1], v2_a.item)).sum((-1))
        mac_v1 = RingTensor.mul(smac_table.item[0], v1_a.item)
        mac_v2 = RingTensor.mul(smac_table.item[1], v2_a.item)

        v = v1 + v2
        mac_v = mac_v1 + mac_v2

        v = ReplicatedSecretSharing.reshare(v, party)
        mac_v = ReplicatedSecretSharing.reshare(mac_v, party)

        if v.dtype == 'float':
            v_int = v.clone()
            v_int.dtype = 'int'
            mac_v.dtype = 'int'
            MAC_BUFFER.add(v_int, mac_v, mac_key)
        else:
            MAC_BUFFER.add(v, mac_v, mac_key)

        if v.shape[1] == 1:
            return v.reshape(shape)
        else:
            v_tuple = (v[:, i].reshape(shape) for i in range(v.shape[1]))
            return v_tuple

    @staticmethod
    def compare_select(a, b, share_table):
        """
        share_table中有两组元素
        a < b，选择第0组，a >= b，选择第1组
        :param a:
        :param b:
        :param share_table:
        :return:
        """
        x = a - b
        x = x.reshape(-1, 1)
        num = x.shape[0]
        party = a.party

        self_rdx0, _, _ = party.get_param(f'VSigmaKey_{party.party_id}_0', num)
        self_rdx1, _, _ = party.get_param(f'VSigmaKey_{party.party_id}_1', num)
        next_party = party.virtual_party_with_next
        pre_party = party.virtual_party_with_previous
        key_from_next = next_party.get_param(VSigmaKey, num)
        key_from_previous = pre_party.get_param(VSigmaKey, num)
        rdx1, k1, c1 = key_from_previous
        rdx0, k0, c0 = key_from_next

        # from NssMPC.crypto.primitives import SigmaDICF
        # self_k0 = party.get_param(f'SigmaDICFKey_{party.party_id}_0', num)
        # self_rdx0 = self_k0.r_in
        # self_k1 = party.get_param(f'SigmaDICFKey_{party.party_id}_1', num)
        # self_rdx1 = self_k1.r_in
        # next_party = party.virtual_party_with_next
        # pre_party = party.virtual_party_with_previous
        # key_from_next = next_party.get_param(SigmaDICFKey, num)
        # key_from_previous = pre_party.get_param(SigmaDICFKey, num)
        # k1 = key_from_previous
        # rdx1 = k1.r_in
        # k0 = key_from_next
        # rdx0 = k0.r_in

        from NssMPC.crypto.primitives import ReplicatedSecretSharing
        rdx_list = [ReplicatedSecretSharing([self_rdx0.item, self_rdx1.item], party).reshape(-1, 1),
                    ReplicatedSecretSharing([RingTensor.convert_to_ring(0), rdx1.item], party).reshape(-1, 1),
                    ReplicatedSecretSharing([rdx0.item, RingTensor.convert_to_ring(0)], party).reshape(-1, 1)
                    ]

        # rdx_list = [ReplicatedSecretSharing([self_rdx0, self_rdx1], party).reshape(-1, 1),
        #             ReplicatedSecretSharing([RingTensor.convert_to_ring(0), rdx1], party).reshape(-1, 1),
        #             ReplicatedSecretSharing([rdx0, RingTensor.convert_to_ring(0)], party).reshape(-1, 1)
        #             ]

        rdx_list = list_rotate(rdx_list, party.party_id)

        delta0 = x + rdx_list[0]
        delta1 = x + rdx_list[1]
        delta2 = x + rdx_list[2]

        dt1_list = []
        dt2_list = []

        dt1_list.append(recon(delta1, 0))
        dt2_list.append(recon(delta2, 0))

        dt1_list.append(recon(delta2, 1))
        dt2_list.append(recon(delta0, 1))

        dt1_list.append(recon(delta0, 2))
        dt2_list.append(recon(delta1, 2))

        dt1 = dt1_list[party.party_id]
        dt2 = dt2_list[party.party_id]

        v1, pi1 = VSigma.eval(dt1, (k1.to(DEVICE), c1.to(DEVICE)), 0)
        v2, pi2 = VSigma.eval(dt2, (k0.to(DEVICE), c0.to(DEVICE)), 1)

        # v1 = SigmaDICF.eval(dt1, k1.to(DEVICE), 0)
        # v2 = SigmaDICF.eval(dt2, k0.to(DEVICE), 1)
        # v2 = (v2 - 1) * -1

        if party.party_id == 0:
            v1_a = b2a(v1, party.virtual_party_with_previous)
            v2_a = b2a(v2, party.virtual_party_with_next)
        elif party.party_id == 1:
            v1_a = b2a(v1, party.virtual_party_with_previous)
            v2_a = b2a(v2, party.virtual_party_with_next)
        elif party.party_id == 2:
            v2_a = b2a(v2, party.virtual_party_with_next)
            v1_a = b2a(v1, party.virtual_party_with_previous)
        else:
            raise Exception("Party id error!")

        v1_a_0 = RingTensor.convert_to_ring(1) - v1_a
        v2_a_0 = -v2_a

        v1 = share_table.item[0][:share_table.shape[0] // 2, 0].reshape(-1, 1) * v1_a + \
             share_table.item[0][:share_table.shape[0] // 2, 1].reshape(-1, 1) * v1_a_0
        v2 = share_table.item[1][:share_table.shape[0] // 2, 0].reshape(-1, 1) * v2_a + \
             share_table.item[1][:share_table.shape[0] // 2, 1].reshape(-1, 1) * v2_a_0

        mac_v1 = share_table.item[0][share_table.shape[0] // 2:, 0].reshape(-1, 1) * v1_a + \
                 share_table.item[0][share_table.shape[0] // 2:, 1].reshape(-1, 1) * v1_a_0
        mac_v2 = share_table.item[1][share_table.shape[0] // 2:, 0].reshape(-1, 1) * v2_a + \
                 share_table.item[1][share_table.shape[0] // 2:, 1].reshape(-1, 1) * v2_a_0

        v = v1 + v2
        mac_v = mac_v1 + mac_v2

        v = ReplicatedSecretSharing.reshare(v.item, party)
        mac_v = ReplicatedSecretSharing.reshare(mac_v.item, party)

        # 这里不做mac_check，最后统一做
        return v.reshape((num, -1)), mac_v.reshape((num, -1))


def secure_ge(x, y):
    """
    Gets the most significant bit of an RSS sharing ⟨x⟩
    :param x: an RSS sharing ⟨x⟩
    :param y: an RSS sharing ⟨y⟩
    :return: the most significant bit of x
    """
    z = x - y
    # dtype = x.dtype
    # x.dtype = y.dtype = 'int'

    shape = z.shape

    res = MSBWithOS.msb_without_mac_check(z)

    # mac_check(res, mac_v, mac_key)

    # res.dtype = dtype
    return (res.view(shape) * res.scale - 1) * -1


def secure_eq(x, y):
    z = x - y

    shape = z.shape
    party = z.party
    z = z.reshape(-1, 1)
    num = z.shape[0]

    self_rdx0, _ = party.get_param(f'VOSKey_{party.party_id}_0', num)
    self_rdx1, _ = party.get_param(f'VOSKey_{party.party_id}_1', num)
    next_party = party.virtual_party_with_next
    pre_party = party.virtual_party_with_previous
    key_from_next = next_party.get_param(VOSKey, num)
    key_from_previous = pre_party.get_param(VOSKey, num)
    rdx1, k1 = key_from_previous
    rdx0, k0 = key_from_next

    from NssMPC.crypto.primitives import ReplicatedSecretSharing
    rdx_list = [ReplicatedSecretSharing([self_rdx0, self_rdx1], party).reshape(-1, 1),
                ReplicatedSecretSharing([RingTensor.convert_to_ring(0), rdx1], party).reshape(-1, 1),
                ReplicatedSecretSharing([rdx0, RingTensor.convert_to_ring(0)], party).reshape(-1, 1)
                ]

    rdx_list = list_rotate(rdx_list, party.party_id)

    delta0 = z + rdx_list[0]
    delta1 = z + rdx_list[1]
    delta2 = z + rdx_list[2]

    dt1_list = []
    dt2_list = []

    dt1_list.append(recon(delta1, 0))
    dt2_list.append(recon(delta2, 0))

    dt1_list.append(recon(delta2, 1))
    dt2_list.append(recon(delta0, 1))

    dt1_list.append(recon(delta0, 2))
    dt2_list.append(recon(delta1, 2))

    dt1 = dt1_list[party.party_id]
    dt2 = dt2_list[party.party_id]

    v1_, pi1 = VDPF.eval(dt1, k1.to(DEVICE), 0)
    v2_, pi2 = VDPF.eval(dt2, k0.to(DEVICE), 1)

    share_table, mac_key, smac_table = x.party.get_param(MACKey, num)
    v1 = (share_table.item[0] * RingTensor(v1_))
    v2 = (share_table.item[1] * RingTensor(v2_))

    mac_v1 = RingTensor.mul(smac_table.item[0], RingTensor(v1_))
    mac_v2 = RingTensor.mul(smac_table.item[1], RingTensor(v2_))

    v = v1 + v2
    mac_v = mac_v1 + mac_v2

    v = ReplicatedSecretSharing.reshare(v, party)
    mac_v = ReplicatedSecretSharing.reshare(mac_v, party)

    if v.dtype == 'float':
        res_int = v.clone()
        res_int.dtype = 'int'
        mac_v.dtype = 'int'
        MAC_BUFFER.add(res_int, mac_v, mac_key)
    else:
        MAC_BUFFER.add(v, mac_v, mac_key)

    v.dtype = x.dtype
    return v.view(shape) * x.scale
