import unittest

import torch

from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb import secure_ge_msb
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb_with_os import secure_ge
from NssMPC.secure_model.mpc_party.honest_majority import HonestMajorityParty

id = 1
Party = HonestMajorityParty(id=id)
Party.set_multiplication_provider()
Party.set_trunc_provider()
Party.set_conditional_oblivious_selection_provider()
Party.set_comparison_provider()
Party.online()

test_sizes = Party.receive(0)
warmup_times = Party.receive(0)
run_times = Party.receive(0)


class TestRssMalicious(unittest.TestCase):
    def setUp(self):
        self.share_x = Party.receive(0)
        self.share_y = Party.receive(0)

    @classmethod
    def tearDownClass(cls):
        Party.close()

    def run_test(self, test_func):
        for i in range(warmup_times + run_times):
            test_func()
            torch.cuda.empty_cache()

    # def test_01_esorics(self):
    #     self.run_test(lambda: secure_ge(self.share_x, self.share_y))

    def test_02_msb(self):
        self.run_test(lambda: secure_ge_msb(self.share_x, self.share_y))


def parametrize(testcase_klass, data_amounts):
    """Generate test cases for different data amounts."""
    test_loader = unittest.TestLoader()
    test_names = test_loader.getTestCaseNames(testcase_klass)
    suite = unittest.TestSuite()
    for name in test_names:
        for _ in data_amounts:
            suite.addTest(testcase_klass(name))
    return suite


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    suite.addTests(parametrize(TestRssMalicious, test_sizes))
    return suite


if __name__ == '__main__':
    unittest.main()
