import torch

from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.division import secure_div

from NssMPC.secure_model.mpc_party import HonestMajorityParty
# from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import open
from debug.crypto.protocol.replicate_secret_sharing.div_in_honest_majority.crypten_div import crypten_div

party = HonestMajorityParty(2)
party.set_multiplication_provider()
party.set_conditional_oblivious_selection_provider()
party.set_trunc_provider()
party.set_div_provider()
party.online()

nums = party.receive(0)

for num in nums:
    a_share = party.receive(0)
    b_share = party.receive(0)

    for _ in range(10):
        secure_div(a_share, b_share)
        torch.cuda.empty_cache()

    # for _ in range(10):
    #     crypten_div(a_share, b_share)
# open(res)


party.close()
