import joblib
import torch
from NssMPC.application.decision_tree.evaluation.DT.preparation import train_datasets, synthetic_models
from NssMPC.application.decision_tree.evaluation.decision_tree.decision_tree import DecisionTree
from NssMPC.application.decision_tree.evaluation.decision_tree.mostree import MosTree
from NssMPC.common.utils import comm_count, get_time
from NssMPC.secure_model.mpc_party import HonestMajorityParty


def infer_uci_datasets():
    datasets = ['wine', 'breast_cancer', 'digits', 'spambase', 'diabetes', 'boston', 'mnist']

    for dataset in datasets:
        clf = train_datasets(dataset)
        x = Party.receive(1)

        print(f"================={dataset}==mostree=====================")
        dt = MosTree(Party)
        dt.setup(clf)
        for _ in range(1):
            comm_count(Party.communicator, get_time, dt.evaluation, x)
            torch.cuda.empty_cache()

        print(f"================={dataset}==our work=====================")
        dt = DecisionTree(Party)
        dt.setup(clf)
        for _ in range(1):
            comm_count(Party.communicator, get_time, dt.evaluation, x)
            torch.cuda.empty_cache()
            
            
def infer_synthetic_datasets():
    for model in synthetic_models:
        print(f"============={model}=============")
        clf = joblib.load(f'../../model/{model}.pkl')
        x = Party.receive(1)

        dt = DecisionTree(Party)
        dt.setup(clf)
        for _ in range(10):
            comm_count(Party.communicator, get_time, dt.evaluation, x)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    party_id = 0
    Party = HonestMajorityParty(party_id)
    Party.set_conditional_oblivious_selection_provider()
    Party.set_multiplication_provider()
    Party.set_trunc_provider()
    Party.set_oblivious_selection_provider()
    Party.online()
    
    # infer_uci_datasets()
    infer_synthetic_datasets()

    Party.close()
