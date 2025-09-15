import torch

from NssMPC import RingTensor, ReplicatedSecretSharing
from NssMPC.crypto.protocols.look_up_table import LookUp
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.max import max_x_y
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb_with_os import MSBWithOS, \
    secure_ge
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.relu import relu
from NssMPC.secure_model.mpc_party import HonestMajorityParty, SemiHonest3PCParty
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import open, mac_check

party = SemiHonest3PCParty(1)
party.set_look_up_table_provider()

party.online()

a_share = party.receive(0)
out = LookUp.eval3(a_share)
print(open(out).convert_to_real_field())

party.close()
