import torch

from NssMPC import RingTensor, ArithmeticSecretSharing
from NssMPC.common.utils.common_utils import list_rotate
from NssMPC.config import data_type, DEBUG_LEVEL
from NssMPC.crypto.aux_parameter import SigmaDICFKey
from NssMPC.crypto.primitives import SigmaDICF


def orca_select_3(z):
    shape = z.shape
    if z.party.party_id == 2:
        res = RingTensor.zeros(z.shape, z.dtype, z.device)
        pass
    else:
        # 求 ge_res
        key = z.party.get_param(SigmaDICFKey, z.numel())
        if DEBUG_LEVEL:
            r_in = [key.r_in, RingTensor.convert_to_ring(0)]
        else:
            r_in = [key.r_in.reshape(z.shape), RingTensor.convert_to_ring(0)]
        r_in = list_rotate(r_in, z.party.party_id)

        z_shift = z.__class__(r_in, z.party) + z.flatten()

        z.party.send((z.party.party_id + 1) % 2, z_shift.item[z.party.party_id])
        z_shift_other = z.party.receive((z.party.party_id + 1) % 2)
        z_shift = z_shift.item[0] + z_shift.item[1] + z_shift_other

        z_shift.dtype = 'int'
        ge_res = SigmaDICF.eval(z_shift, key, z.party.party_id).view(shape)
        z_shift.dtype = z.dtype

        # 获取orca select_key
        from NssMPC.crypto.primitives.boolean_secret_sharing.boolean_secret_sharing import BooleanSecretSharing
        r_in_1 = key.r_s_in
        r_in_2 = key.r_in

        res_shift = BooleanSecretSharing((ge_res + r_in_1) % 2, z.party)
        # 类型转换为bool减小通信量
        res_shift.item = res_shift.item.to(torch.bool)
        z.party.send((z.party.party_id + 1) % 2, res_shift.item)
        res_shift_item_other = z.party.receive((z.party.party_id + 1) % 2)
        res_shift = res_shift.item ^ res_shift_item_other
        res_shift.tensor = res_shift.tensor.to(data_type)

        # orca select
        res = RingTensor.where(res_shift, (z.party.party_id - r_in_1) * z_shift - r_in_2 + key.select_key.w
                               , r_in_1 * z_shift + key.select_key.w - key.select_key.z).reshape(shape)

    # 22 转 32
    rand = z.__class__.rand_like(z, z.party)
    res = res + rand.item[0] - rand.item[1]
    z.party.send((z.party.party_id + 2) % 3, res)
    res_other = z.party.receive((z.party.party_id + 1) % 3)
    res = z.__class__([res, res_other], z.party)
    return res
