from NssMPC.crypto.primitives.oblivious_transfer.oblivious_select_dpf import ObliviousSelect
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional import open, receive_share_from
from NssMPC.secure_model.mpc_party import HonestMajorityParty

Party = HonestMajorityParty(1)
Party.set_oblivious_selection_provider()
Party.online()
table = receive_share_from(0, Party)
X = receive_share_from(0, Party)
print("preprocess done")
res = ObliviousSelect.selection(table, X)
print(open(res))
