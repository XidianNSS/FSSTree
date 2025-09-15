import csv
import os
import time
import unittest
from time import sleep

import torch

from NssMPC import RingTensor
from NssMPC.common.utils import comm_count, get_time, bytes_convert
from NssMPC.config import DEBUG_LEVEL, DEVICE, BIT_LEN
from NssMPC.crypto.primitives.arithmetic_secret_sharing import ReplicatedSecretSharing
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb import secure_ge_msb
from NssMPC.crypto.protocols.replicated_secret_sharing.honest_majority_functional.msb_with_os import secure_ge

from NssMPC.secure_model.mpc_party.honest_majority import HonestMajorityParty

# 定义测试规模
# test_sizes = [100, 1000000]
# warmup_times = 0
# run_times = 1

test_sizes = [100, 10000, 1000000]
warmup_times = 0
run_times = 1

id = 0
Party = HonestMajorityParty(id=id)
Party.set_multiplication_provider()
Party.set_trunc_provider()
Party.set_conditional_oblivious_selection_provider()
Party.set_comparison_provider()
Party.online()

Party.send(1, test_sizes)
Party.send(2, test_sizes)
Party.send(1, warmup_times)
Party.send(2, warmup_times)
Party.send(1, run_times)
Party.send(2, run_times)


class TestRssMalicious(unittest.TestCase):
    results = None

    def __init__(self, methodName='runTest', data_amount=0):
        super(TestRssMalicious, self).__init__(methodName)
        self.data_amount = data_amount

    @classmethod
    def setUpClass(cls):
        cls.results = []

    def setUp(self):
        self.x = torch.rand([self.data_amount, 1]).to(DEVICE)
        self.y = torch.rand([self.data_amount, 1]).to(DEVICE)

        x_0, x_1, x_2 = ReplicatedSecretSharing.share(RingTensor.convert_to_ring(self.x))
        Party.send(1, x_1)
        Party.send(2, x_2)
        self.share_x = x_0
        x_0.party = Party

        y_0, y_1, y_2 = ReplicatedSecretSharing.share(RingTensor.convert_to_ring(self.y))
        Party.send(1, y_1)
        Party.send(2, y_2)
        self.share_y = y_0
        y_0.party = Party

    @classmethod
    def tearDownClass(cls):
        file_name = f'{BIT_LEN}_{DEVICE}_{DEBUG_LEVEL}_test_results.csv'
        file_exists = os.path.isfile(file_name)
        with open(file_name, 'a', newline='') as csvfile:
            fieldnames = ['Test Method'] + [f'{amt}' for amt in test_sizes]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader()

            method_results = {}
            for result in cls.results:
                method = result['Test Method']
                amount = result['Test Data Amount']
                value = result['Result Value']
                if method not in method_results:
                    method_results[method] = {f'{amt}': '' for amt in test_sizes}
                method_results[method][f'{amount}'] = value

            for method, values in method_results.items():
                row = {'Test Method': method}
                row.update(values)
                writer.writerow(row)
        Party.close()

    def tearDown(self):
        self.__class__.results.append({
            'Test Method': self._testMethodName,
            'Test Data Amount': self.data_amount,
            'Result Value': self.result
        })

    def run_test(self, test_func):
        sum = 0
        send_round = 0
        recv_round = 0
        send = 0
        recv = 0
        for i in range(warmup_times):
            test_func()
        for i in range(run_times):
            start_send_round = Party.communicator.comm_rounds['send']
            start_recv_round = Party.communicator.comm_rounds['recv']
            start_send = Party.communicator.comm_bytes['send']
            start_recv = Party.communicator.comm_bytes['recv']
            start_time = time.perf_counter()
            test_func()
            end_time = time.perf_counter()
            end_send_round = Party.communicator.comm_rounds['send']
            end_recv_round = Party.communicator.comm_rounds['recv']
            end_send = Party.communicator.comm_bytes['send']
            end_recv = Party.communicator.comm_bytes['recv']
            send_round = end_send_round - start_send_round
            recv_round = end_recv_round - start_recv_round
            send = bytes_convert(end_send - start_send)
            recv = bytes_convert(end_recv - start_recv)
            sum += end_time - start_time
            torch.cuda.empty_cache()
        self.result = sum / run_times

        print(f"Test {self._testMethodName} with data amount {self.data_amount} took {self.result} seconds")
        print(f"Communication costs:\n\tsend rounds: {send_round}\t\t"
              f"send bytes: {send}.")
        print(f"\trecv rounds: {recv_round}\t\t"
              f"recv bytes: {recv}.")

    def test_01_esorics(self):
        self.run_test(lambda: secure_ge(self.share_x, self.share_y))


    def test_02_msb(self):
        self.run_test(lambda: secure_ge_msb(self.share_x, self.share_y))


def parametrize(testcase_klass, data_amounts):
    test_loader = unittest.TestLoader()
    test_names = test_loader.getTestCaseNames(testcase_klass)
    suite = unittest.TestSuite()
    for name in test_names:
        for data_amount in data_amounts:
            suite.addTest(testcase_klass(name, data_amount))
    return suite


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    suite.addTests(parametrize(TestRssMalicious, test_sizes))
    return suite


if __name__ == '__main__':
    unittest.main()
