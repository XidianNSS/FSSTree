from NssMPC.config import SCALE_BIT
from NssMPC.crypto.aux_parameter.look_up_table_keys.div_key import Negexp2key
from NssMPC.crypto.protocols.look_up_table import LookUp
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb_with_os import secure_ge


def secure_div(x, y):
    """三方诚实大多数除法，使用查表计算
    """
    neg_exp2_k = get_neg_exp2_k(y)
    a = x * neg_exp2_k
    b = y * neg_exp2_k
    w = b * (-2) + 2.9142
    e0 = -(b * w) + 1
    e1 = e0 * e0
    return a * w * (e0 + 1) * (e1 + 1)


def get_neg_exp2_k(divisor):
    """获取到y需要放缩的2^k值"""
    party = divisor.party

    from NssMPC import ReplicatedSecretSharing, RingTensor
    power_of_2 = RingTensor([2 ** i for i in range(1, 2 * SCALE_BIT + 1)])
    zero = RingTensor.zeros_like(power_of_2)

    if party.party_id == 0:
        power_of_2_share = ReplicatedSecretSharing([power_of_2, zero])
    elif party.party_id == 1:
        power_of_2_share = ReplicatedSecretSharing([zero, zero])
    else:
        power_of_2_share = ReplicatedSecretSharing([zero, power_of_2])

    dtype_y = divisor.dtype
    divisor.dtype = 'int'
    k = secure_ge(divisor.view(-1, 1), power_of_2_share).sum(-1).reshape(divisor.shape)
    divisor.dtype = dtype_y
    num = divisor.numel()
    self_nexp2_key0 = divisor.party.get_param(f'Negexp2key_{party.party_id}_0', num)
    self_nexp2_key1 = divisor.party.get_param(f'Negexp2key_{party.party_id}_1', num)
    next_party = party.virtual_party_with_next
    pre_party = party.virtual_party_with_previous
    next_nexp2_key = next_party.get_param(Negexp2key, num)
    pre_nexp2_key = pre_party.get_param(Negexp2key, num)
    neg_exp2_k = LookUp.eval3_honesty_mojority(k + 1, self_nexp2_key0.look_up_key, self_nexp2_key1.look_up_key,
                                next_nexp2_key.look_up_key, pre_nexp2_key.look_up_key, self_nexp2_key0.table)
    neg_exp2_k.dtype = divisor.dtype
    return neg_exp2_k
