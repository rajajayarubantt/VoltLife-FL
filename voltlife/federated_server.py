"""
Federated Learning Server strategy
"""

import flwr as fl
import numpy as np

class SaveModelStrategy(fl.server.strategy.FedAvg):
    """Custom strategy that saves the best model"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_loss = float('inf')
        self.best_parameters = None
    
    def aggregate_fit(self, server_round, results, failures):
        """Aggregate model parameters and track best model"""
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        
        if aggregated_parameters is not None:
            losses = [res.metrics['loss'] for _, res in results]
            avg_loss = np.mean(losses)
            
            print(f"Round {server_round}: Avg loss = {avg_loss:.4f}")
            
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self.best_parameters = aggregated_parameters
        
        return aggregated_parameters, aggregated_metrics
    
    def get_best_parameters(self):
        """Return the best model parameters"""
        return self.best_parameters
