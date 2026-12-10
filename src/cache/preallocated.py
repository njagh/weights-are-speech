import torch
from typing import Optional, Tuple, List

class PreAllocatedKVCache:
    """
    A stateless pre-allocated KV Cache implementation for autoregressive decoding.
    
    Unlike the dynamic KVCache which concatenates tensors on every step,
    this implementation allocates the full buffer at initialization and
    writes new K/V values directly into the buffer using an index pointer.
    
    This cache does NOT track its own position. It relies entirely on the caller
    (Model) to specify the position (start_pos) for reading and writing.
    
    Attributes:
        n_layers (int): Number of transformer layers.
        batch_size (int): Batch size.
        max_seq_len (int): Maximum sequence length (context window).
        n_kv_groups (int): Number of KV groups (heads for K/V).
        head_dim (int): Dimension of each head.
        dtype (torch.dtype): Data type of the cache tensors.
        device (torch.device): Device where the cache resides.
        
        k_buffer (torch.Tensor): Pre-allocated buffer for keys. Shape: (n_layers, batch, max_seq_len, n_kv_groups, head_dim)
        v_buffer (torch.Tensor): Pre-allocated buffer for values. Same shape as k_buffer.
    """
    
    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        max_seq_len: int,
        n_kv_groups: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu"
    ):
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.n_kv_groups = n_kv_groups
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        
        # Pre-allocate buffers
        # Shape: (n_layers, batch, max_seq_len, n_kv_groups, head_dim)
        self.k_buffer = torch.zeros(
            (n_layers, batch_size, max_seq_len, n_kv_groups, head_dim),
            dtype=dtype,
            device=device
        )
        self.v_buffer = torch.zeros(
            (n_layers, batch_size, max_seq_len, n_kv_groups, head_dim),
            dtype=dtype,
            device=device
        )
        
        # REMOVED: self.current_pos = 0
        
    def get(self, layer_idx: int, start_pos: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Retrieve the cached K and V tensors for a specific layer up to start_pos.
        
        Args:
            layer_idx (int): Index of the layer.
            start_pos (int): The number of past tokens to retrieve (0 means empty).
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (k, v) tensors of shape 
                (batch, n_kv_groups, start_pos, head_dim).
                Returns None if start_pos is 0.
        """
        if layer_idx < 0 or layer_idx >= self.n_layers:
            return None
            
        if start_pos == 0:
            return None
            
        # Slice the buffer up to start_pos
        # Buffer shape: (n_layers, batch, max_seq_len, n_kv_groups, head_dim)
        # Sliced shape: (batch, start_pos, n_kv_groups, head_dim)
        k_sliced = self.k_buffer[layer_idx, :, :start_pos, :, :]
        v_sliced = self.v_buffer[layer_idx, :, :start_pos, :, :]
        
        # Transpose to match the expected layout for GroupedQueryAttention:
        # Expected: (batch, n_kv_groups, seq_len, head_dim)
        # Current:  (batch, seq_len, n_kv_groups, head_dim)
        k = k_sliced.transpose(1, 2)
        v = v_sliced.transpose(1, 2)
        
        return (k, v)
    
    def update(self, layer_idx: int, start_pos: int, new_k: torch.Tensor, new_v: torch.Tensor) -> None:
        """
        Update the cache with NEW K and V tensors for a specific layer.
        
        The caller (Model) is responsible for providing ONLY the new tokens
        and the correct start_pos where they should be written.
        
        Args:
            layer_idx (int): Index of the layer.
            start_pos (int): The position index where new tokens should be written.
            new_k (torch.Tensor): New key tensor of shape (batch, n_kv_groups, new_seq_len, head_dim).
            new_v (torch.Tensor): New value tensor of shape (batch, n_kv_groups, new_seq_len, head_dim).
        """
        if layer_idx < 0 or layer_idx >= self.n_layers:
            raise IndexError(f"Layer index {layer_idx} out of range [0, {self.n_layers})")
            
        batch_size, n_kv_groups, new_seq_len, head_dim = new_k.shape
        
        # Validate shapes
        if batch_size != self.batch_size:
            raise ValueError(f"Batch size mismatch: expected {self.batch_size}, got {batch_size}")
        if n_kv_groups != self.n_kv_groups:
            raise ValueError(f"KV groups mismatch: expected {self.n_kv_groups}, got {n_kv_groups}")
        if head_dim != self.head_dim:
            raise ValueError(f"Head dimension mismatch: expected {self.head_dim}, got {head_dim}")
        
        if start_pos + new_seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length overflow: start_pos={start_pos}, new_seq_len={new_seq_len}, max_seq_len={self.max_seq_len}")
            
        # Permute new_k/new_v to match buffer layout
        # new_k: (batch, n_kv_groups, new_seq_len, head_dim) -> (batch, new_seq_len, n_kv_groups, head_dim)
        new_k_permuted = new_k.transpose(1, 2)
        new_v_permuted = new_v.transpose(1, 2)
        
        # Write to buffer
        # Buffer shape: (n_layers, batch, max_seq_len, n_kv_groups, head_dim)
        self.k_buffer[layer_idx, :, start_pos:start_pos + new_seq_len, :, :] = new_k_permuted
        self.v_buffer[layer_idx, :, start_pos:start_pos + new_seq_len, :, :] = new_v_permuted
        
        # REMOVED: self.current_pos += new_seq_len
        
    def reset(self) -> None:
        """
        Reset the cache state.
        Since the cache is stateless, this does nothing to the buffer data.
        """
        pass
        
    def get_all(self) -> List[Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], ...]]:
        """
        Return the full internal cache state (for testing/debugging).
        Since the cache is stateless, we cannot return a meaningful state without start_pos.
        Returns a list of None for all layers.
        """
        return [None] * self.n_layers
        
    def __getitem__(self, idx: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        raise NotImplementedError("Use get(layer_idx, start_pos) instead.")
