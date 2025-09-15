from NssMPC import ReplicatedSecretSharing, RingTensor
from NssMPC.common.utils.common_utils import list_rotate
from NssMPC.config import DEVICE
from NssMPC.config.runtime import MAC_BUFFER
from NssMPC.crypto.aux_parameter.function_secret_sharing_keys.vsigma_key import VSigmaKey
from NssMPC.crypto.primitives.function_secret_sharing.vsigma import VSigma
from NssMPC.crypto.protocols.arithmetic_secret_sharing.semi_honest_functional import b2a
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import recon, MACKey, mac_check
from NssMPC.crypto.protocols.replicated_secret_sharing.semi_honest_functional import mul_with_out_trunc


def max_x_y(x, y, share_table=None):
    z = x - y
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)
    dtype = x.dtype
    z.dtype = 'int'
    shape = z.shape
    z = z.reshape(-1, 1)
    num = z.shape[0]
    party = z.party

    self_rdx0, _, _ = party.get_param(f'VSigmaKey_{party.party_id}_0', num)
    self_rdx1, _, _ = party.get_param(f'VSigmaKey_{party.party_id}_1', num)
    next_party = party.virtual_party_with_next
    pre_party = party.virtual_party_with_previous
    key_from_next = next_party.get_param(VSigmaKey, num)
    key_from_previous = pre_party.get_param(VSigmaKey, num)
    rdx1, k1, c1 = key_from_previous
    rdx0, k0, c0 = key_from_next

    rdx_list = [ReplicatedSecretSharing([self_rdx0.item, self_rdx1.item], party),
                ReplicatedSecretSharing([RingTensor.convert_to_ring(0), rdx1.item], party),
                ReplicatedSecretSharing([rdx0.item, RingTensor.convert_to_ring(0)], party)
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

    v1, pi1 = VSigma.eval(dt1, (k1.to(DEVICE), c1.to(DEVICE)), 0)
    v2, pi2 = VSigma.eval(dt2, (k0.to(DEVICE), c0.to(DEVICE)), 1)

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
    if share_table is None:
        share_table, mac_key, smac_table = z.party.get_param(MACKey, num)
        # z.dtype = dtype
        share_table = x.__class__.cat([x, y], dim=-1)
        smac_table = smac_table.__class__.cat([smac_table, smac_table], dim=-1)
        smac_table = mul_with_out_trunc(share_table, smac_table)
    else:
        share_table = share_table[0]
        smac_table = share_table[1]
        mac_key = None

    # v1_a = RingTensor.convert_to_ring(1) - v1_a
    # v2_a = RingTensor.convert_to_ring(1) - v2_a
    v1_a_1 = v1_a
    v1_a_0 = RingTensor.convert_to_ring(1) - v1_a_1
    v1_a = v1_a.__class__.cat([v1_a_0, v1_a_1], dim=-1)
    v2_a_1 = v2_a
    v2_a_0 = RingTensor.convert_to_ring(1) - v2_a_1
    v2_a = v1_a.__class__.cat([v2_a_0, v2_a_1], dim=-1)

    share_table.party = z.party

    # v1 = (share_table.item[0] * v1_a.item)
    # v2 = (share_table.item[1] * v2_a.item)
    v1 = (share_table.item[0] * v1_a.item).sum(-1)
    v2 = (share_table.item[1] * v2_a.item).sum(-1)

    # mac_v1 = RingTensor.mul(smac_table.item[0], v1_a.item)
    # mac_v2 = RingTensor.mul(smac_table.item[1], v2_a.item)
    mac_v1 = (RingTensor.mul(smac_table.item[0], v1_a.item)).sum((-1))
    mac_v2 = (RingTensor.mul(smac_table.item[1], v2_a.item)).sum((-1))

    v = v1 + v2
    mac_v = mac_v1 + mac_v2

    v = ReplicatedSecretSharing.reshare(v, party).reshape(shape)
    mac_v = ReplicatedSecretSharing.reshare(mac_v, party).reshape(shape)

    if v.dtype == 'float':
        v_int = v.clone()
        v_int.dtype = 'int'
        mac_v.dtype = 'int'
        MAC_BUFFER.add(v_int, mac_v, mac_key)
        # mac_check(v_int, mac_v, mac_key)
    else:
        MAC_BUFFER.add(v, mac_v, mac_key)
        # mac_check(v, mac_v, mac_key)
    return v
