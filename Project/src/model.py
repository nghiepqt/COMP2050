import torch
import torch.nn as nn

class BaselineMLP(nn.Module):
    """
    Baseline Multi-Layer Perceptron (MLP) architecture for multi-class malware classification.
    This class is designed modularly to easily allow extension and customization (variations)
    by overriding the network structure, activation function, or loss computation.
    """
    def __init__(self, input_dim, hidden_dims=[64, 32], output_dim=10, activation_fn=nn.ReLU):
        """
        Initialize the MLP model.
        
        Parameters:
        -----------
        input_dim : int
            Number of input features (matches the number of data columns after preprocessing).
        hidden_dims : list of int
            List of sizes for the hidden layers (e.g., [64, 32]).
        output_dim : int
            Number of output nodes (defaults to 10 for multi-class classification).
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
        
        # Define the default loss function for the baseline model
        self.criterion = nn.CrossEntropyLoss()

    def compute_loss(self, outputs, targets):
        """
        Computes the loss for the model. 
        Encapsulating this method allows subclasses (variations) to implement 
        custom loss functions (like Weighted Cross-Entropy or Focal Loss) 
        without changing the training loop script.
        """
        return self.criterion(outputs, targets)
        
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
            # pyrefly: ignore [bad-argument-type]
            layers.append(self.activation_fn())
            prev_dim = h_dim
            
        # Add the output layer (returning logits)
        layers.append(nn.Linear(prev_dim, self.output_dim))
        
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


class VariantMLP(BaselineMLP):
    """
    Variant Multi-Layer Perceptron (MLP) architecture integrating:
      1. Custom Logit-Adjusted Softmax (from scratch) to correct class imbalance bias.
      2. Custom Class-Weighted Cross Entropy Loss (from scratch) for balanced learning.
    """
    def __init__(self, input_dim, class_counts, tau=1.0, hidden_dims=[64, 32], output_dim=10, activation_fn=nn.ReLU):
        """
        Initialize the Variant MLP model.
        
        Parameters:
        -----------
        input_dim : int
            Number of input features.
        class_counts : list or np.ndarray or torch.Tensor
            Sample counts for each of the 10 classes in the training set.
        tau : float
            Logit adjustment scaling factor hyperparameter (default: 1.0).
        """
        super(VariantMLP, self).__init__(input_dim, hidden_dims, output_dim, activation_fn)
        self.tau = tau
        
        # Convert class counts to tensor
        counts = torch.tensor(class_counts, dtype=torch.float32)
        total_samples = torch.sum(counts)
        
        # Calculate class prior probabilities \pi_i = Count_i / Total_Samples
        # Shape: (output_dim,)
        priors = counts / total_samples
        
        # Calculate balanced weights w_i = Total_Samples / (Num_Classes * Count_i)
        # Shape: (output_dim,)
        weights = total_samples / (output_dim * counts)
        
        # Register buffers so they are automatically moved to GPU/device along with the model
        self.register_buffer("priors_tensor", priors)
        self.register_buffer("weights_tensor", weights)
        
    def forward(self, x):
        r"""
        Forward pass with Custom Logit-Adjusted Softmax implemented from scratch.
        
        Mathematical Formulation:
          \tilde{x}_i = x_i + \tau * \log(\pi_i)
        """
        # 1. Obtain raw logits from the base feedforward network: x_i
        raw_logits = self.network(x)
        
        # 2. Compute log of prior probabilities: \log(\pi_i)
        # We add a tiny epsilon (1e-12) to avoid log(0)
        log_priors = torch.log(self.priors_tensor + 1e-12)
        
        # 3. Apply logit adjustment shift: \tilde{x}_i = x_i + \tau * \log(\pi_i)
        adjusted_logits = raw_logits + self.tau * log_priors
        
        return adjusted_logits

    def compute_loss(self, outputs, targets):
        r"""
        Custom Class-Weighted Cross Entropy Loss implemented from scratch using basic tensor ops.
        Protects against numerical instability using the Log-Sum-Exp subtraction trick.
        
        Mathematical Formulation:
          \mathcal{L} = - \frac{1}{\sum_b w_{y_b}} \sum_b w_{y_b} \log(\text{Softmax}(\tilde{\mathbf{x}}_b)_{y_b})
        """
        # outputs shape: (Batch_Size, Num_Classes) -> Adjusted logits (\tilde{x})
        # targets shape: (Batch_Size,) -> Class indices (y)
        
        # Step 1: Log-Sum-Exp Trick for Numerical Stability
        # Let m = max_j \tilde{x}_{b,j}
        # \log \sum_j \exp(\tilde{x}_{b,j}) = m + \log \sum_j \exp(\tilde{x}_{b,j} - m)
        max_logits, _ = torch.max(outputs, dim=1, keepdim=True) # Shape: (Batch_Size, 1)
        shifted_logits = outputs - max_logits                  # Shape: (Batch_Size, Num_Classes)
        sum_exp = torch.sum(torch.exp(shifted_logits), dim=1, keepdim=True) # Shape: (Batch_Size, 1)
        
        # Log-partition function: log_sum_exp = m + log(\sum \exp(\tilde{x} - m))
        log_sum_exp = max_logits + torch.log(sum_exp)          # Shape: (Batch_Size, 1)
        
        # Step 2: Calculate Log-Softmax: \log(p_{b,i}) = \tilde{x}_{b,i} - log_sum_exp
        log_probs = outputs - log_sum_exp                      # Shape: (Batch_Size, Num_Classes)
        
        # Step 3: Extract Log-probabilities of ground-truth target classes
        # Use torch.gather to select the log-probability corresponding to the true target index
        targets_unsqueezed = targets.view(-1, 1)               # Shape: (Batch_Size, 1)
        gathered_log_probs = torch.gather(log_probs, dim=1, index=targets_unsqueezed).squeeze(1) # Shape: (Batch_Size,)
        
        # Step 4: Apply balanced class weights w_{y_b} to target classes
        # Get weight vector corresponding to each sample's target label in the batch
        sample_weights = self.weights_tensor[targets]          # Shape: (Batch_Size,)
        
        # Step 5: Compute weighted average loss
        # Loss = - \sum (w_i * \log p_i) / \sum w_i
        loss = -torch.sum(sample_weights * gathered_log_probs) / torch.sum(sample_weights)
        
        return loss


if __name__ == "__main__":
    # Quick test of the model architectures
    dummy_input = torch.randn(5, 76)  # Assume batch_size = 5, 76 input features
    dummy_targets = torch.tensor([0, 4, 5, 7, 9], dtype=torch.long)
    
    # Mock class counts representing severe imbalance
    mock_class_counts = [350000, 300, 400, 4000, 30000, 29000, 4500, 16000, 2000, 200]
    
    print("[*] Testing BaselineMLP:")
    model_base = BaselineMLP(input_dim=76)
    output_base = model_base(dummy_input)
    loss_base = model_base.compute_loss(output_base, dummy_targets)
    print(f"    - Output shape: {output_base.shape}")
    print(f"    - Loss value:  {loss_base.item():.5f}")
    
    print("\n[*] Testing VariantMLP:")
    model_variant = VariantMLP(input_dim=76, class_counts=mock_class_counts, tau=1.0)
    output_variant = model_variant(dummy_input)
    loss_variant = model_variant.compute_loss(output_variant, dummy_targets)
    print(f"    - Output shape: {output_variant.shape}")
    print(f"    - Loss value:  {loss_variant.item():.5f}")

