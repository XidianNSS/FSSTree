from NssMPC.application.neural_network.party import NeuralNetworkCS


def max_(a, b):
    return a >= b


client = NeuralNetworkCS(type='client')
client.activate_by_gelu()
client.online()

a_1 = client.receive()
b_1 = client.receive()

res = max_(a_1, b_1)
print(res.restore().convert_to_real_field())
