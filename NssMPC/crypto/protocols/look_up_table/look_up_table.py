#  This file is part of the NssMPClib project.
#  Copyright (c) 2024 XDU NSS lab,
#  Licensed under the MIT license. See LICENSE in the project root for license information.

from NssMPC.common.ring.ring_tensor import RingTensor
from NssMPC.common.utils.common_utils import list_rotate

from NssMPC.config import DEBUG_LEVEL, data_type
from NssMPC.config.runtime import MAC_BUFFER
from NssMPC.crypto.aux_parameter.look_up_table_keys.lut_key import LookUpKey, LookUpKey3


class LookUp(object):
    """
    This class defines a look-up table (LUT) used for efficiently calculating values of functions such as `tanh`.
    """

    @staticmethod
    def eval(x, key: LookUpKey, table: RingTensor):
        """
        Uses the look-up table (LUT) to compute function values efficiently.

        This method finds the function value corresponding to `x` in the provided `table`,
        reducing computation overhead compared to direct function calculation.

        :param x: The input parameter for the function.
        :type x: RingTensor
        :param key: The key used in the look-up table algorithm.
        :type key: LookUpKey
        :param table: A `RingTensor` representing the look-up table containing precomputed function values.
        :type table: RingTensor
        :return: The result of the function evaluation, represented as a `RingTensor`.
        :rtype: RingTensor
        """
        shape = x.shape
        x = x.flatten()

        key.phi.party = x.party
        key.phi *= x.scale  # TODO: 临时修正
        key.phi.dtype = x.dtype
        x_shift_shared = key.phi - x
        x_shift = x_shift_shared.restore().convert_to_real_field().to(data_type)
        y = key.onehot_value
        y.party = x.party
        if DEBUG_LEVEL == 2:
            y = y.reshape(1, -1)

        u = x.__class__.rotate(y, shifts=-x_shift)  # TODO: GPU环境下，先转cpu，算完乘法后再转gpu或许更快
        res = (u * table).sum(-1)
        res.dtype = x.dtype

        return res.reshape(shape)

    @staticmethod
    def eval3(x):
        """三方半诚实查表"""
        shape = x.shape
        x = x.flatten()
        if x.party.party_id != 2:
            key = x.party.get_param(LookUpKey3, x.numel())
            from NssMPC.config.configs import DEBUG_LEVEL
            if DEBUG_LEVEL:
                r_in = [key.r, RingTensor.convert_to_ring(0)]
            else:
                r_in = [key.r.reshape(x.shape), RingTensor.convert_to_ring(0)]
            r_in = list_rotate(r_in, x.party.party_id)

            x_shift_shared = x - x.__class__(r_in, x.party)
            x.party.send((x.party.party_id + 1) % 2, x_shift_shared.item[x.party.party_id])
            x_other = x.party.receive((x.party.party_id + 1) % 2)
            x_shift = x_shift_shared.item[0] + x_shift_shared.item[1] + x_other
            x_shift.dtype = 'int'
            out = key.table[x_shift.tensor]
        else:
            out = RingTensor.zeros(shape, x.dtype, x.device)
            pass

        rand = x.__class__.rand_like(x, x.party)
        out = out + rand.item[0] - rand.item[1]
        x.party.send((x.party.party_id + 2) % 3, out)
        out_other = x.party.receive((x.party.party_id + 1) % 3)
        out = x.__class__([out, out_other], x.party)
        out.dtype = x.dtype

        return out.reshape(shape)

    @staticmethod
    def eval3_honesty_mojority(x, self_key0: LookUpKey, self_key1: LookUpKey, next_key: LookUpKey, pre_key: LookUpKey,
                               table: RingTensor):
        shape = x.shape
        x = x.reshape(-1, 1)
        party = x.party
        next_onehot_value = next_key.onehot_value.item
        pre_onehot_value = pre_key.onehot_value.item
        from NssMPC import ReplicatedSecretSharing
        rdx_list = [ReplicatedSecretSharing([self_key0.phi.item, self_key1.phi.item], party),
                    ReplicatedSecretSharing([RingTensor.convert_to_ring(0), pre_key.phi.item], party),
                    ReplicatedSecretSharing([next_key.phi.item, RingTensor.convert_to_ring(0)], party)
                    ]

        rdx_list = list_rotate(rdx_list, party.party_id)

        delta0 = x - rdx_list[0]
        delta1 = x - rdx_list[1]
        delta2 = x - rdx_list[2]
        dt1_list = []
        dt2_list = []

        from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import recon, MACKey
        dt1_list.append(recon(delta1, 0))
        dt2_list.append(recon(delta2, 0))

        dt1_list.append(recon(delta2, 1))
        dt2_list.append(recon(delta0, 1))

        dt1_list.append(recon(delta0, 2))
        dt2_list.append(recon(delta1, 2))

        dt_pre = dt1_list[party.party_id]
        dt_next = dt2_list[party.party_id]

        from NssMPC.config import DEBUG_LEVEL
        if DEBUG_LEVEL == 2:
            pre_onehot_value = pre_onehot_value.reshape(1, -1)
            next_onehot_value = next_onehot_value.reshape(1, -1)

        u_with_pre = RingTensor.rotate(pre_onehot_value, shifts=dt_pre)
        u_with_next = RingTensor.rotate(next_onehot_value, shifts=dt_next)

        w_pre = (u_with_pre * table).sum(-1)
        w_next = (u_with_next * table).sum(-1)

        share_table, mac_key, smac_table = x.party.get_param(MACKey, 1)
        res = w_pre * share_table.item[0] + w_next * share_table.item[1]
        m_res = w_pre * smac_table.item[0] + w_next * smac_table.item[1]
        res = ReplicatedSecretSharing.reshare(res, party)
        m_res = ReplicatedSecretSharing.reshare(m_res, party)

        if res.dtype == 'float':
            res_int = res.clone()
            res_int.dtype = 'int'
            m_res.dtype = 'int'
            MAC_BUFFER.add(res_int, m_res, mac_key)
        else:
            MAC_BUFFER.add(res, m_res, mac_key)

        return res.reshape(shape)
