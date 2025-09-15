from NssMPC.config import VCMP_SPLIT_LEN
from NssMPC.crypto.aux_parameter import *
from NssMPC.crypto.aux_parameter.function_secret_sharing_keys.vsigma_key import VSigmaKey
from NssMPC.crypto.aux_parameter.look_up_table_keys.div_key import Negexp2key
from NssMPC.crypto.aux_parameter.look_up_table_keys.lut_key import LookUpKey3
from NssMPC.crypto.aux_parameter.select_keys.vos_key import VOSKey
# from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functionality import RssTruncAuxParams
from NssMPC.crypto.aux_parameter.truncation_keys.rss_trunc_aux_param import RssTruncAuxParams
from NssMPC.crypto.aux_parameter.truncation_keys.wrap_param import Wrap3
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.compare import MaliciousCMPKey, MACKey

gen_num = 100

AssMulTriples.gen_and_save(gen_num, saved_name='2PCBeaver', num_of_party=2, type_of_generation='TTP')
AssMulTriples.gen_and_save(gen_num, saved_name='3PCBeaver', num_of_party=3, type_of_generation='TTP')
BooleanTriples.gen_and_save(gen_num, num_of_party=2, type_of_generation='TTP')
Wrap.gen_and_save(gen_num)
Wrap3.gen_and_save(gen_num)
GrottoDICFKey.gen_and_save(gen_num)
RssMulTriples.gen_and_save(gen_num)
DICFKey.gen_and_save(gen_num)
SigmaDICFKey.gen_and_save(gen_num)
ReciprocalSqrtKey.gen_and_save(gen_num)
DivKey.gen_and_save(gen_num)
GeLUKey.gen_and_save(gen_num)
RssTruncAuxParams.gen_and_save(gen_num)
B2AKey.gen_and_save(gen_num)
TanhKey.gen_and_save(gen_num)
MACKey.gen_and_save(gen_num)

MaliciousCMPKey.gen_and_save(gen_num, 'MaliciousCMPKey_0', VCMP_SPLIT_LEN)
MaliciousCMPKey.gen_and_save(gen_num, 'MaliciousCMPKey_1', VCMP_SPLIT_LEN)
MaliciousCMPKey.gen_and_save(gen_num, 'MaliciousCMPKey_2', VCMP_SPLIT_LEN)

VOSKey.gen_and_save(gen_num, 'VOSKey_0')
VOSKey.gen_and_save(gen_num, 'VOSKey_1')
VOSKey.gen_and_save(gen_num, 'VOSKey_2')

VSigmaKey.gen_and_save(gen_num, 'VSigmaKey_0')
VSigmaKey.gen_and_save(gen_num, 'VSigmaKey_1')
VSigmaKey.gen_and_save(gen_num, 'VSigmaKey_2')

SigmaDICFKey.gen_and_save(gen_num, 'SigmaDICFKey_0')
SigmaDICFKey.gen_and_save(gen_num, 'SigmaDICFKey_1')
SigmaDICFKey.gen_and_save(gen_num, 'SigmaDICFKey_2')

B2AKey.gen_and_save(gen_num, 'B2AKey_0')
B2AKey.gen_and_save(gen_num, 'B2AKey_1')
B2AKey.gen_and_save(gen_num, 'B2AKey_2')

LookUpKey3.gen_and_save(gen_num)

Negexp2key.gen_and_save(gen_num, 'Negexp2key_0')
Negexp2key.gen_and_save(gen_num, 'Negexp2key_1')
Negexp2key.gen_and_save(gen_num, 'Negexp2key_2')

RssTruncAuxParams.gen_and_save(gen_num, 10)
RssTruncAuxParams.gen_and_save(gen_num, 50)
RssTruncAuxParams.gen_and_save(gen_num, 100)
RssTruncAuxParams.gen_and_save(gen_num, 120)
RssTruncAuxParams.gen_and_save(gen_num, 500)
RssTruncAuxParams.gen_and_save(gen_num, 512)
RssTruncAuxParams.gen_and_save(gen_num, 1000)
RssTruncAuxParams.gen_and_save(gen_num, 1024)
RssTruncAuxParams.gen_and_save(gen_num, 1437)
RssTruncAuxParams.gen_and_save(gen_num, 2000)
RssTruncAuxParams.gen_and_save(gen_num, 2048)
RssTruncAuxParams.gen_and_save(gen_num, 4000)
RssTruncAuxParams.gen_and_save(gen_num, 4096)
RssTruncAuxParams.gen_and_save(gen_num, 5000)
RssTruncAuxParams.gen_and_save(gen_num, 6000)
RssTruncAuxParams.gen_and_save(gen_num, 8000)
RssTruncAuxParams.gen_and_save(gen_num, 8192)
RssTruncAuxParams.gen_and_save(gen_num, 10000)
RssTruncAuxParams.gen_and_save(gen_num, 20000)
RssTruncAuxParams.gen_and_save(gen_num, 30000)
RssTruncAuxParams.gen_and_save(gen_num, 40000)
RssTruncAuxParams.gen_and_save(gen_num, 50000)
