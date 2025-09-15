from NssMPC import ReplicatedSecretSharing, RingTensor
from NssMPC.crypto.protocols.replicated_secret_sharing.semi_honest_functional.comparison import secure_ge
from NssMPC.crypto.protocols.replicated_secret_sharing.semi_honest_functional.select import orca_select_3
from NssMPC.secure_model.mpc_party import SemiHonest3PCParty

id = 2

# Party = HonestMajorityParty(id=id)
Party = SemiHonest3PCParty(id=id)
Party.set_comparison_provider()
Party.online()
share_table = ReplicatedSecretSharing([RingTensor([-1, -1]), RingTensor([2, 3])], Party)
print(share_table.restore())
shared_x = Party.receive(0)
shared_y = Party.receive(0)
# print(shared_tensor)

# add_result = shared_tensor + shared_tensor
# res = add_result.restore()
#
# print(res)

# res = secure_ge(shared_x, shared_y)
res = orca_select_3(shared_x - shared_y) + shared_y
# mul_result = mul_result.view((-1, 1))
res = res.restore()
print(res.convert_to_real_field())
Party.close()
