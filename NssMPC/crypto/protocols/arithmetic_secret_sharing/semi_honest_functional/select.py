import torch

from NssMPC import RingTensor
from NssMPC.config import data_type
from NssMPC.crypto.aux_parameter import SigmaDICFKey
from NssMPC.crypto.primitives import SigmaDICF


def orca_select(z):
    """输入z，输出1{z >= 0} * z"""
    # 求 ge_res
    shape = z.shape
    key = z.party.get_param(SigmaDICFKey, z.numel())
    z_shift = z.__class__(key.r_in, z.party) + z.flatten()
    z_shift = z_shift.restore()
    z_shift.dtype = 'int'
    ge_res = SigmaDICF.eval(z_shift, key, z.party.party_id).view(shape)
    z_shift.dtype = z.dtype

    # 获取orca select_key
    from NssMPC.crypto.primitives.arithmetic_secret_sharing import ArithmeticSecretSharing
    from NssMPC.crypto.primitives.boolean_secret_sharing.boolean_secret_sharing import BooleanSecretSharing
    r_in_1 = key.r_s_in
    r_in_2 = key.r_in

    res_shift = BooleanSecretSharing((ge_res + r_in_1) % 2, z.party)
    # 类型转换为bool减小通信量
    res_shift.item = res_shift.item.to(torch.bool)
    res_shift = res_shift.restore()
    res_shift.tensor = res_shift.tensor.to(data_type)

    # orca select
    return ArithmeticSecretSharing(
        RingTensor.where(res_shift, (z.party.party_id - r_in_1) * z_shift - r_in_2 + key.select_key.w
                         , r_in_1 * z_shift + key.select_key.w - key.select_key.z).reshape(shape), z.party)
