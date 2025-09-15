import torch
from NssMPC import RingTensor, ReplicatedSecretSharing
from NssMPC.application.decision_tree.evaluation.DT.preparation import load_datasets, synthetic_datasets, depths
from NssMPC.application.decision_tree.evaluation.decision_tree.decision_tree import DecisionTree
from NssMPC.application.decision_tree.evaluation.decision_tree.mostree import MosTree
from NssMPC.config import DEVICE, data_type
from NssMPC.secure_model.mpc_party import HonestMajorityParty
import time


def infer_uci_datasets():
    datasets = ['wine', 'breast_cancer', 'digits', 'spambase', 'diabetes', 'boston', 'mnist']

    for dataset in datasets:
        data, _ = load_datasets(dataset)
        x = data[:100, :]
        x = torch.tensor(x.tolist(), device=DEVICE).to(data_type)
        print(x.shape)

        x = RingTensor.convert_to_ring(x)
        x = ReplicatedSecretSharing.gen_and_share(x, Party)

        print(f"================={dataset}==mostree=====================")
        dt = MosTree(Party)
        dt.setup()
        for _ in range(1):
            res = dt.evaluation(x)
            print(res)
            torch.cuda.empty_cache()

        print(f"================={dataset}==our work=====================")
        dt = DecisionTree(Party)
        dt.setup()
        for _ in range(1):
            res = dt.evaluation(x)
            print(res)
            torch.cuda.empty_cache()
            
            
def infer_synthetic_datasets():
    for dataset in synthetic_datasets:
        for depth in depths:
            print(f"============={dataset}_d{depth}=============")
            data, _ = load_datasets(dataset)
            # x = data[[0], :]
            x = data
            # print(x.shape)
            x = torch.tensor(x.tolist(), device=DEVICE).to(data_type)
            x = RingTensor.convert_to_ring(x)
            x = ReplicatedSecretSharing.gen_and_share(x, Party)

            dt = DecisionTree(Party)
            
            dt.setup()
            
            time_cost = 0
            for _ in range(10):
                start_time = time.time()
                res = dt.evaluation(x)
                time_cost += time.time() - start_time
                print(res)
                torch.cuda.empty_cache()
            print(f"Average time cost for {dataset}_d{depth}: {time_cost / 10:.5f} seconds")


if __name__ == "__main__":
    party_id = 1
    Party = HonestMajorityParty(party_id)
    Party.set_conditional_oblivious_selection_provider()
    Party.set_multiplication_provider()
    Party.set_trunc_provider()
    Party.set_oblivious_selection_provider()
    Party.online()
    
    # infer_uci_datasets()
    infer_synthetic_datasets()

    Party.close()
