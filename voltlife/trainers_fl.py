"""
Federated Learning training with Flower
"""

import torch
import flwr as fl
import pandas as pd
from voltlife import config
from voltlife.federated import IGBTClient
from voltlife.federated_server import SaveModelStrategy
from voltlife.data import FederatedDataSplitter

def train_federated(data, model_type='cnn', use_physics_loss=True):
    print(f"\n{'='*60}")
    print(f"Federated Training: {model_type.upper()} with {'Physics' if use_physics_loss else 'Standard'} Loss")
    print(f"{'='*60}\n")
    
    # Split data into non-IID client partitions
    splitter = FederatedDataSplitter(data)
    client_data_list = splitter.split()
    
    # Create Flower clients with sequential keys (0, 1, 2)
    clients = {
        i: IGBTClient(client_data, model_type, use_physics_loss)
        for i, client_data in enumerate(client_data_list)
    }
    
    num_clients = len(clients)
    print(f"\nCreated {num_clients} federated clients\n")
    
    # Create strategy
    strategy = SaveModelStrategy(
        fraction_fit=config.CLIENT_FRACTION,
        fraction_evaluate=0,
        min_fit_clients=num_clients,
        min_evaluate_clients=0,
        min_available_clients=num_clients,
    )
    
    print(f"Starting federated learning for {config.NUM_ROUNDS} rounds...\n")
    
    history = fl.simulation.start_simulation(
        client_fn=lambda context: clients[context.node_id % num_clients],
        num_clients=num_clients,
        strategy=strategy,
        client_resources={
            "num_cpus": 1,
            "num_gpus": 0.2 if config.DEVICE.type == 'cuda' else 0
        },
        config=fl.server.ServerConfig(num_rounds=config.NUM_ROUNDS),
    )
    
    best_parameters = strategy.get_best_parameters()
    print("\nFederated learning complete!")
    
    return best_parameters, history
