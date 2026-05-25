import torch
import torch.nn as nn

class BaselineMLP(nn.Module):
    """
    Baseline Multi-Layer Perceptron (MLP) architecture for binary malware classification.
    This class is designed modularly to easily allow extension and customization (variations)
    by overriding the network structure or activation function.
    """
    def __init__(self, input_dim, hidden_dims=[64, 32], output_dim=1, activation_fn=nn.ReLU):
        """
        Initialize the MLP model.
        
        Parameters:
        -----------
        input_dim : int
            Number of input features (matches the number of data columns after preprocessing).
        hidden_dims : list of int
            List of sizes for the hidden layers (e.g., [64, 32]).
        output_dim : int
            Number of output nodes (defaults to 1 for binary classification).
        activation_fn : nn.Module
            Activation function for the hidden layers (defaults to nn.ReLU).
        """
        super(BaselineMLP, self).__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.activation_fn = activation_fn
        
        # Build the neural network structure
        self.network = self._build_network()
        
    def _build_network(self):
        """
        Dynamically builds the hidden layers and the output layer.
        This method is isolated to allow child classes (variations) to easily override 
        and inject custom mechanisms (like Dropout, BatchNorm, Skip Connections).
        """
        layers = []
        
        # Initialize the size of the previous layer (starts with input_dim)
        prev_dim = self.input_dim
        
        # Add hidden layers (Dense/Linear layers + Activation)
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(self.activation_fn())
            prev_dim = h_dim
            
        # Add the output layer
        layers.append(nn.Linear(prev_dim, self.output_dim))
        
        # Add Sigmoid activation for binary classification
        layers.append(nn.Sigmoid())
        
        # Package all layers into a Sequential block
        return nn.Sequential(*layers)
        
    def forward(self, x):
        """
        Forward pass of the model.
        
        Parameters:
        -----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim).
            
        Returns:
        --------
        torch.Tensor
            Predicted probabilities of shape (batch_size, output_dim).
        """
        return self.network(x)


# --- SUGGESTED VARIATION FRAMEWORK ---
# You can inherit from BaselineMLP and override the _build_network() method
# to create your own variation later. Example:
#
# class VariationMLP(BaselineMLP):
#     def __init__(self, input_dim, dropout_rate=0.3, **kwargs):
#         self.dropout_rate = dropout_rate
#         super(VariationMLP, self).__init__(input_dim, **kwargs)
#
#     def _build_network(self):
#         layers = []
#         prev_dim = self.input_dim
#         for h_dim in self.hidden_dims:
#             layers.append(nn.Linear(prev_dim, h_dim))
#             layers.append(nn.BatchNorm1d(h_dim)) # Inject BatchNorm
#             layers.append(self.activation_fn())
#             layers.append(nn.Dropout(self.dropout_rate)) # Inject Dropout
#             prev_dim = h_dim
#         layers.append(nn.Linear(prev_dim, self.output_dim))
#         layers.append(nn.Sigmoid())
#         return nn.Sequential(*layers)

if __name__ == "__main__":
    # Quick test of the model structure
    dummy_input = torch.randn(5, 76)  # Assume batch_size = 5, 76 input features
    model = BaselineMLP(input_dim=76, hidden_dims=[64, 32])
    dummy_output = model(dummy_input)
    
    print("[*] Checking BaselineMLP architecture:")
    print(model)
    print(f"[*] Input shape: {dummy_input.shape}")
    print(f"[*] Output shape: {dummy_output.shape}")
    print(f"[*] Output values (bounded in [0, 1] via Sigmoid):\n{dummy_output.detach().numpy()}")
