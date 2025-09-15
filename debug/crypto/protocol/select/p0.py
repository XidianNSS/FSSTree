import torch

from NssMPC import RingTensor, ArithmeticSecretSharing
from NssMPC.config import DEVICE
from NssMPC.secure_model.mpc_party import SemiHonestCS

p0 = SemiHonestCS(type='server')
p0.set_comparison_provider()
p0.online()

x = torch.rand([10, 10]).to(DEVICE)
y = torch.rand([1, 12]).to(DEVICE)
x_ring = RingTensor.convert_to_ring(x)
x_0, x_1 = ArithmeticSecretSharing.share(x_ring, 2)
p0.send(x_1)
share_x = x_0
x_0.party = p0
y_ring = RingTensor.convert_to_ring(y)
y_0, y_1 = ArithmeticSecretSharing.share(y_ring, 2)
p0.send(y_1)
share_y = y_0
y_0.party = p0

p0.close()