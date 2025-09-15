import torch
from NssMPC.application.decision_tree.evaluation.decision_tree.decision_tree import DecisionTree
from NssMPC.application.decision_tree.evaluation.decision_tree.mostree import MosTree
from NssMPC.secure_model.mpc_party import HonestMajorityParty
from NssMPC.application.decision_tree.evaluation.DT.preparation import sample_sizes, feature_sizes, depths
import time


def infer_uci_datasets():
    datasets = ['wine', 'breast_cancer', 'digits', 'spambase', 'diabetes', 'boston', 'mnist']

    for dataset in datasets:
        x = Party.receive(1)

        print(f"================={dataset}==mostree=====================")
        dt = MosTree(Party)
        dt.setup()
        for _ in range(1):
            dt.evaluation(x)
            torch.cuda.empty_cache()

        print(f"================={dataset}==our work=====================")
        dt = DecisionTree(Party)
        dt.setup()
        for _ in range(1):
            dt.evaluation(x)
            torch.cuda.empty_cache()


def infer_synthetic_datasets():
    for n_samples in sample_sizes:
        for n_features in feature_sizes:
            for depth in depths:
                print(f"=============n{n_samples}_f{n_features}_d{depth}=============")

                x = Party.receive(1)

                dt = DecisionTree(Party)
                
                dt.setup()
                
                time_cost = 0
                for _ in range(10):
                    start_time = time.time()
                    dt.evaluation(x)
                    time_cost += time.time() - start_time
                    torch.cuda.empty_cache()
                print(f"Average time cost: {time_cost / 10:.5f} s")

if __name__ == "__main__":
    party_id = 2
    Party = HonestMajorityParty(party_id)
    Party.set_conditional_oblivious_selection_provider()
    Party.set_multiplication_provider()
    Party.set_trunc_provider()
    Party.set_oblivious_selection_provider()
    Party.online()   
    
    # infer_uci_datasets()
    infer_synthetic_datasets()

    Party.close()