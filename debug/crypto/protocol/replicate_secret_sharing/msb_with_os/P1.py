from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb import secure_ge_msb
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb_with_os import secure_ge
from NssMPC.secure_model.mpc_party import HonestMajorityParty
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import open

id = 1
Party = HonestMajorityParty(id=id)
Party.set_multiplication_provider()
Party.set_trunc_provider()
Party.set_conditional_oblivious_selection_provider()
Party.set_comparison_provider()
Party.online()

test_sizes = Party.receive(0)

run_times = Party.receive(0)

for test_size in test_sizes:
    print(f"----------------{test_size}----------------")

    x1 = Party.receive(0)
    y1 = Party.receive(0)

    print(f"----------------ours----------------")
    for _ in range(10):
        secure_ge(x1, y1)

    print(f"----------------msb----------------")
    for _ in range(10):
        secure_ge_msb(x1, y1)
