import torch

from NssMPC import ReplicatedSecretSharing, RingTensor
from NssMPC.common.utils import comm_count, get_time
from NssMPC.config import DEVICE
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb import secure_ge_msb
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb_with_os import secure_ge
from NssMPC.secure_model.mpc_party import HonestMajorityParty
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import open

id = 0
Party = HonestMajorityParty(id=id)
Party.set_multiplication_provider()
Party.set_trunc_provider()
Party.set_conditional_oblivious_selection_provider()
Party.set_comparison_provider()
Party.online()

test_sizes = [100, 10000, 1000000]
Party.send(1, test_sizes)
Party.send(2, test_sizes)

run_times = 10
Party.send(1, run_times)
Party.send(2, run_times)

for test_size in test_sizes:
    print(f"----------------{test_size}----------------")

    X = torch.rand(test_size).to(DEVICE)
    Y = torch.rand(test_size).to(DEVICE)
    x0, x1, x2 = ReplicatedSecretSharing.share(RingTensor.convert_to_ring(X))
    x0.party = Party
    Party.send(1, x1)
    Party.send(2, x2)
    y0, y1, y2 = ReplicatedSecretSharing.share(RingTensor.convert_to_ring(Y))
    y0.party = Party
    Party.send(1, y1)
    Party.send(2, y2)

    print(f"----------------ours----------------")
    for _ in range(10):
        comm_count(Party.communicator, get_time, secure_ge, x0, y0)

    print(f"----------------msb----------------")
    for _ in range(10):
        comm_count(Party.communicator, get_time, secure_ge_msb, x0, y0)
