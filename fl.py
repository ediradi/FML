"""
Flower simulation for Adult Income.

Task 2:
- IID federated learning
- FedAvg
- Evaluation of the global model after every round

Task 4:
- Aggregation strategies: FedAvg (weighted / unweighted), FedProx, FedAvgM, FedMedian
"""

from __future__ import annotations

from collections import OrderedDict

import flwr as fl
import numpy as np

from model import (
    MLP,
    evaluate,
    get_weights,
    set_seed,
    set_weights,
    train,
)


# -----------------------------------------------------------
# Client
# -----------------------------------------------------------

class AdultClient(fl.client.NumPyClient):

    def __init__(
        self,
        cid: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        lr: float = 1e-3,
        local_epochs: int = 1,
        batch_size: int = 64,
    ):
        self.cid = cid
        self.X_train = X_train
        self.y_train = y_train

        self.lr = lr
        self.local_epochs = local_epochs
        self.batch_size = batch_size

        self.model = MLP(in_dim=X_train.shape[1])

    def get_parameters(self, config):
        return get_weights(self.model)

    def fit(self, parameters, config):

        set_weights(self.model, parameters)

        seed = int(config.get("seed", 0)) + self.cid
        set_seed(seed)

        train(
            self.model,
            self.X_train,
            self.y_train,
            epochs=config.get("local_epochs", self.local_epochs),
            lr=config.get("lr", self.lr),
            batch_size=config.get("batch_size", self.batch_size),
            proximal_mu=float(config.get("proximal_mu", 0.0)),  # set by FedProx
            seed=seed,
        )

        return (
            get_weights(self.model),
            len(self.X_train),
            {},
        )

    def evaluate(self, parameters, config):

        set_weights(self.model, parameters)

        metrics = evaluate(
            self.model,
            self.X_train,
            self.y_train,
        )

        return (
            float(metrics["loss"]),
            len(self.X_train),
            {
                "accuracy": float(metrics["accuracy"]),
                "f1": float(metrics["f1"]),
            },
        )


# -----------------------------------------------------------
# Server-side evaluation
# -----------------------------------------------------------

def make_evaluate_fn(
    X_test,
    y_test,
):

    history = []

    def evaluate_fn(server_round, parameters, config):

        model = MLP(in_dim=X_test.shape[1])

        set_weights(model, parameters)

        metrics = evaluate(
            model,
            X_test,
            y_test,
        )

        history.append(
            {
                "round": server_round,
                **metrics,
            }
        )

        print(
            f"Round {server_round:3d} | "
            f"Acc={metrics['accuracy']:.4f} "
            f"F1={metrics['f1']:.4f} "
            f"AUC={metrics['roc_auc']:.4f}"
        )

        return metrics["loss"], {
            k: float(v)
            for k, v in metrics.items()
            if k != "loss"
        }

    return evaluate_fn, history


# -----------------------------------------------------------
# Aggregation strategies (Task 4)
# -----------------------------------------------------------

class FedAvgUnweighted(fl.server.strategy.FedAvg):
    """FedAvg with a plain mean: every client counts equally, regardless of its data size."""

    def aggregate_fit(self, server_round, results, failures):
        for _, fit_res in results:
            fit_res.num_examples = 1
        return super().aggregate_fit(server_round, results, failures)


STRATEGIES = {
    "fedavg": fl.server.strategy.FedAvg,
    "fedavg_unweighted": FedAvgUnweighted,
    "fedprox": fl.server.strategy.FedProx,      # kwargs: proximal_mu
    "fedavgm": fl.server.strategy.FedAvgM,      # kwargs: server_learning_rate, server_momentum
    "fedmedian": fl.server.strategy.FedMedian,
}


# -----------------------------------------------------------
# Simulation
# -----------------------------------------------------------

def run_fedavg(
    X_train,
    y_train,
    X_test,
    y_test,
    partitions,
    rounds: int = 20,
    local_epochs: int = 1,
    lr: float = 1e-3,
    batch_size: int = 64,
    strategy: str = "fedavg",
    strategy_kwargs: dict | None = None,
    seed: int | None = None,
):
    """Runs one FL simulation and returns the per-round metrics on (X_test, y_test).

    strategy: key of STRATEGIES, strategy_kwargs are passed to the Flower strategy.
    seed: fixes the initial global model and the client shuffling (None = random init).
    """

    n_clients = len(partitions)

    evaluate_fn, metrics_history = make_evaluate_fn(
        X_test,
        y_test,
    )

    def client_fn(context):

        cid = int(context.node_config["partition-id"])

        idx = partitions[cid]

        return AdultClient(
            cid=cid,
            X_train=X_train[idx],
            y_train=y_train[idx],
            lr=lr,
            local_epochs=local_epochs,
            batch_size=batch_size,
        ).to_client()

    # The server sets the initial global model (FedAvgM needs it for its momentum update)
    if seed is not None:
        set_seed(seed)
    initial_parameters = fl.common.ndarrays_to_parameters(
        get_weights(MLP(in_dim=X_train.shape[1]))
    )

    strategy = STRATEGIES[strategy](
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=n_clients,
        min_evaluate_clients=n_clients,
        min_available_clients=n_clients,
        evaluate_fn=evaluate_fn,
        initial_parameters=initial_parameters,
        on_fit_config_fn=lambda rnd: {
            "lr": lr,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "seed": 1000 * (seed or 0) + rnd,  # different shuffling per run and round
        },
        **(strategy_kwargs or {}),
    )

    backend_config = {
        "client_resources": {
            "num_cpus": 1,
        }
    }

    fl_history  = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=n_clients,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1},
    )

    return metrics_history 