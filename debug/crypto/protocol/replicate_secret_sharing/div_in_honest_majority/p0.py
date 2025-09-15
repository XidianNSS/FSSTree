import torch

from NssMPC import RingTensor, ReplicatedSecretSharing
from NssMPC.common.utils import comm_count, get_time
from NssMPC.config import DEVICE
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.division import secure_div
from NssMPC.secure_model.mpc_party import HonestMajorityParty
# from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import open
from debug.crypto.protocol.replicate_secret_sharing.div_in_honest_majority.crypten_div import crypten_div

party = HonestMajorityParty(0)
party.set_conditional_oblivious_selection_provider()
party.set_multiplication_provider()
party.set_trunc_provider()
party.set_div_provider()
party.online()

# 数据
print(DEVICE)
nums = [1, 10, 100, 1000, 10000, 100000]
party.send(1, nums)
party.send(2, nums)

for num in nums:
    print(f"------------{num}-------------")
    a = torch.rand(num, device=DEVICE)
    a_ring = RingTensor.convert_to_ring(a)
    a_shares = ReplicatedSecretSharing.share(a_ring)

    b = torch.rand(num, device=DEVICE)
    b_ring = RingTensor.convert_to_ring(b)
    b_shares = ReplicatedSecretSharing.share(b_ring)

    a_share = a_shares[0]
    a_share.party = party
    party.send(1, a_shares[1])
    party.send(2, a_shares[2])

    b_share = b_shares[0]
    b_share.party = party
    party.send(1, b_shares[1])
    party.send(2, b_shares[2])

    # 协议
    print(f"---------------ours------------------")
    for _ in range(10):
        # comm_count(party.communicator, get_time, secure_div, a_share, b_share)
        secure_div(a_share, b_share)
        torch.cuda.empty_cache()

    # print(f"-----------------crypten-----------------")
    # for _ in range(10):
    #     comm_count(party.communicator, get_time, crypten_div, a_share, b_share)

# # 结果
# res_open = open(res)
# print(res_open)
# print(res_open.convert_to_real_field())
#
# real_value = a / b
# print("real value: ", real_value)
# print(f"difference: {real_value - res_open.convert_to_real_field()}")

party.close()
