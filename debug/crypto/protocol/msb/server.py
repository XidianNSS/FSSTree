import torch

from NssMPC import RingTensor, ArithmeticSecretSharing
from NssMPC.application.neural_network.party import NeuralNetworkCS
from NssMPC.common.utils import comm_count


def max_(a, b):
    return a >= b


server = NeuralNetworkCS(type='server')
server.activate_by_gelu()
server.online()

a = torch.rand([100000])

print('a ', a)
b = torch.tensor(10000000.0)
print('b ', b)
a_ring = RingTensor.convert_to_ring(a)
b_ring = RingTensor.convert_to_ring(b)

a_0, a_1 = ArithmeticSecretSharing.share(a_ring, 2)
server.send(a_1)
a_0.party = server

b_0, b_1 = ArithmeticSecretSharing.share(b_ring, 2)
server.send(b_1)
b_0.party = server

res = comm_count(server.communicator, max_, a_0, b_0)
res = res.restore().convert_to_real_field()

print(res.sum())
