import torch
from NssMPC.common.utils.debug_utils import comm_count, get_time
from NssMPC.config.configs import SCALE_BIT
from NssMPC.secure_model.mpc_party import HonestMajorityParty
from NssMPC import RingTensor, ReplicatedSecretSharing, ArithmeticSecretSharing
from NssMPC.crypto.primitives.function_secret_sharing.vdpf import VDPF



def offline(n):
    # 密钥生成
    r_ring = RingTensor.random([1], 'float')
    r_shares = ArithmeticSecretSharing.share(r_ring)

    k0, k1 = VDPF.gen(1, r_ring, RingTensor.convert_to_ring(1))
    # print("Generated keys for VDPF:", k0, k1)

    party.send(1,(r_shares[1], k1))
    party.send(2,(r_shares[0], k0))

    # 计算，p1为密钥方
    r_share, k = party.receive(1)
    r_share.party = party
    # print("Received shares and keys for VDPF:", r_share, k)

    res, h = VDPF.eval(RingTensor.arange(-SCALE_BIT, SCALE_BIT + 1, dtype='float').repeat(n), k, 0)
    # print("DPF vector evaluated:", res, "with verification mark:", h)

    t = res.sum()
    # print("Sum of evaluated DPF vector:", t)

    s = r_share - RingTensor.arange(-SCALE_BIT, SCALE_BIT + 1, dtype='float').repeat(n) * RingTensor(res)
    # print("Final secret share after subtraction:", s)

    party.send(2, (t, s))
    party.receive(2)

    # 计算，p2为密钥方
    r_share, k = party.receive(2)
    r_share.party = party
    # print("Received shares and keys for VDPF:", r_share, k)

    res, h = VDPF.eval(RingTensor.arange(-SCALE_BIT, SCALE_BIT + 1, dtype='float').repeat(n), k, 1)
    # print("DPF vector evaluated:", res, "with verification mark:", h)

    t = res.sum()
    # print("Sum of evaluated DPF vector:", t)

    s = r_share - RingTensor.arange(-SCALE_BIT, SCALE_BIT + 1, dtype='float').repeat(n) * RingTensor(res)
    # print("Final secret share after subtraction:", s)

    party.send(1, (t, s))
    party.receive(1)


party = HonestMajorityParty(0)
party.online()

num = [1, 10, 100, 1000, 10000, 100000]
for n in num:
    print(f"------------{n}-------------")
    for _ in range(10):
        comm_count(party.communicator, get_time, offline, n)
        torch.cuda.empty_cache()


print("Offline phase completed.")

party.close()
