#  This file is part of the NssMPClib project.
#  Copyright (c) 2024 XDU NSS lab,
#  Licensed under the MIT license. See LICENSE in the project root for license information.

from NssMPC.common.ring import *
from NssMPC.config.configs import SCALE, DEBUG_LEVEL, data_type, RING_MAX
from NssMPC.crypto.aux_parameter.truncation_keys.rss_trunc_aux_param import RssTruncAuxParams
from NssMPC.crypto.aux_parameter.truncation_keys.wrap_param import Wrap3, Wrap
from NssMPC.crypto.primitives.arithmetic_secret_sharing._arithmetic_base import RingPair
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.base import open


def truncate_preprocess_online(share, scale=SCALE):
    """
    Prepare the parameters needed to blind the input before the truncation.

    The truncation method implemented in this document is derived from "ABY3 <https://eprint.iacr.org/2018/403.pdf>",
    which is used to generate the parameters needed fo truncation.

    :param share: The share to truncate.
    :type share: ReplicatedSecretSharing
    :param scale: The scale of the number to be truncated.
    :type scale: int
    :return: The auxiliary parameter of the truncation method from ABY3.
    :rtype: ReplicatedSecretSharing
    """
    # TODO:临时使用的方法
    # 这里直接生成随机数r 直接限制其生成范围使执行recon时不超环，直接在本地进行trunc
    party = share.party
    from NssMPC.crypto.primitives.arithmetic_secret_sharing import ReplicatedSecretSharing
    from NssMPC.config.configs import HALF_RING
    r_hat_local = RingTensor.random(share.shape, down_bound=-HALF_RING, upper_bound=HALF_RING)
    r_local = r_hat_local // scale
    r_local.dtype = 'int'  # 在换上进行trunc计算，当成int来看
    r_hat = ReplicatedSecretSharing.share(r_hat_local)
    r_hat.dtype = 'int'
    r = ReplicatedSecretSharing.share(r_local)
    return r_hat, r


def truncate_online(share, scale=SCALE):
    """
    Truncate the input `share` with method from ABY3.

    :param share: The RSS share to be truncated.
    :type share: ReplicatedSecretSharing
    :param scale: The scale of the number to be truncated.
    :type scale: int
    :return: Result of the truncation.
    :rtype: ReplicatedSecretSharing
    """
    # 使用ABY3的trunc2进行计算
    # 该方法的核心思想是使用一个预先计算的r和其trunc值r'对秘密分享的数据进行盲化，然后恢复成明文 z = x + r，随后再进行计算
    # z' = trunc(z) 最后再用秘密分享的r'对其进行恢复，得到 x' = z' - r'
    # 这一计算步骤使得截断操作发生在明文上，因此不用考虑秘密分享恢复的超环问题，但是仍然存在 x+r的超环问题
    # 因此本实现限定了r的取值范围和x的值域范围 使得 x+r < RingMax
    r, r_t = truncate_preprocess_online(share, scale)
    delta_share = share - r
    delta = open(delta_share)
    delta_trunc = delta // scale
    result = r_t + delta_trunc
    return result


def truncate(share, scale=SCALE):
    """
    Truncate the input `share` with method from ABY3.

    :param share: The RSS share to be truncated.
    :type share: ReplicatedSecretSharing
    :param scale: The scale of the number to be truncated, defaults to SCALE.
    :type scale: int
    :return: Result of the truncation.
    :rtype: ReplicatedSecretSharing
    """
    if scale == 1:
        return share
    tag = 'RssTruncAuxParams' if scale == SCALE else f'RssTruncAuxParams_{scale}'
    r, r_t = share.party.get_param(tag, share.numel())
    shape = share.shape
    share = share.flatten()
    r.party = share.party
    r_t.party = share.party
    r_t.dtype = 'float'
    r.dtype = 'float'
    delta_share = share - r
    delta = open(delta_share)
    delta_trunc = delta // scale
    result = r_t + delta_trunc
    return result.reshape(shape)


def truncate_cry3(share):
    """
    Truncate the input `share` with method from Crypten3.

    :param share: The RSS share to be truncated.
    :type share: ReplicatedSecretSharing
    :return: Result of the truncation.
    :rtype: ReplicatedSecretSharing
    """
    share_tensor0 = share.item[0].tensor
    share_tensor1 = share.item[1].tensor
    wrap_count0, z0 = _Wraps(share_tensor0, share.party, 0)
    wrap_count1, z1 = _Wraps(share_tensor1, share.party, 1)
    theta_z = open_theta_z([z0, z1], share.party)
    if share.party.party_id == 0:
        wrap_count0 += theta_z

    if share.party.party_id == 2:
        wrap_count1 += theta_z
    share_tensor0 = share_tensor0.div(SCALE, rounding_mode="trunc").to(data_type)
    share_tensor1 = share_tensor1.div(SCALE, rounding_mode="trunc").to(data_type)
    share_tensor0 -= wrap_count0 * 4 * (RING_MAX // 4 // SCALE)
    share_tensor1 -= wrap_count1 * 4 * (RING_MAX // 4 // SCALE)
    return share.__class__(RingPair(RingTensor(share_tensor0, share.dtype, share.device),
                                    RingTensor(share_tensor1, share.dtype, share.device)), share.party)


def _Wraps(share_tensor, party, item):
    # get parameters
    wrap3 = party.get_param(Wrap3, share_tensor.numel())
    r, theta_r = wrap3.r.item.tensor, wrap3.theta_r.item.tensor
    r = r[item]
    theta_r = theta_r[item]

    if not (DEBUG_LEVEL == 2):
        r = r.reshape(share_tensor.shape)
        theta_r = theta_r.reshape(share_tensor.shape)

    # calculate wraps
    beta_xr = Wrap.count_wraps([share_tensor, r])
    z = share_tensor + r
    return beta_xr - theta_r, z


def open_theta_z(x, party):
    """
    Open the theta_z to each party

    :param x: A tensor list like [tensor0, tensor1]
    :type x: List
    :return: The theta_z
    :rtype: Tensor
    :raise ValueError: If the tensor received from the other two parties are not equal.
    """
    # send x0 to P_{i+1}
    party.send((party.party_id + 1) % 3, x[0])
    # receive x2 from P_{i+1}
    x_2_0 = party.receive((party.party_id + 2) % 3)
    # send x1 to P_{i-1}
    party.send((party.party_id + 2) % 3, x[1])
    # receive x2 from P_{i-1}
    x_2_1 = party.receive((party.party_id + 1) % 3)

    cmp = x_2_0 - x_2_1
    # print(cmp)
    cmp = cmp.flatten().sum(axis=0)
    if cmp != 0:
        raise ValueError("The two parties' calculations do not agree, and there may be a malicious party involved!")

    return Wrap.count_wraps([x[0], x[1], x_2_0])
