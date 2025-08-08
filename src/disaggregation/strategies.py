"""
Parameter Disaggregation Strategies

This module implements various strategies for distributing model parameters
across multiple devices or nodes, which can affect TTFT performance.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


class DisaggregationStrategy(ABC):
    """Abstract base class for parameter disaggregation strategies."""
    
    def __init__(self, devices: List[str]):
        self.devices = devices
        self.num_devices = len(devices)
        
    @abstractmethod
    def apply_strategy(self, model: nn.Module) -> nn.Module:
        """Apply the disaggregation strategy to the model."""
        pass
    
    @abstractmethod
    def get_strategy_name(self) -> str:
        """Get the name of the strategy."""
        pass


class LayerWiseDisaggregation(DisaggregationStrategy):
    """Distribute layers across different devices."""
    
    def __init__(self, devices: List[str], layer_distribution: Optional[List[int]] = None):
        super().__init__(devices)
        self.layer_distribution = layer_distribution or self._default_distribution()
    
    def _default_distribution(self) -> List[int]:
        """Default distribution: assign layers round-robin."""
        return list(range(self.num_devices))
    
    def apply_strategy(self, model: nn.Module) -> nn.Module:
        """Apply layer-wise disaggregation."""
        layers = list(model.children())
        
        for i, layer in enumerate(layers):
            device_idx = i % self.num_devices
            layer.to(self.devices[device_idx])
            logger.info(f"Layer {i} moved to device {self.devices[device_idx]}")
        
        return model
    
    def get_strategy_name(self) -> str:
        return "layer_wise"


class ParameterWiseDisaggregation(DisaggregationStrategy):
    """Distribute parameters across devices based on parameter type."""
    
    def __init__(self, devices: List[str], param_distribution: Optional[Dict[str, int]] = None):
        super().__init__(devices)
        self.param_distribution = param_distribution or self._default_param_distribution()
    
    def _default_param_distribution(self) -> Dict[str, int]:
        """Default parameter distribution strategy."""
        return {
            'weight': 0,  # Weights on first device
            'bias': 1,    # Biases on second device
            'norm': 2,    # Normalization on third device
        }
    
    def apply_strategy(self, model: nn.Module) -> nn.Module:
        """Apply parameter-wise disaggregation."""
        for name, param in model.named_parameters():
            param_type = self._get_param_type(name)
            if param_type in self.param_distribution:
                device_idx = self.param_distribution[param_type] % self.num_devices
                param.data = param.data.to(self.devices[device_idx])
                logger.info(f"Parameter {name} moved to device {self.devices[device_idx]}")
        
        return model
    
    def _get_param_type(self, param_name: str) -> str:
        """Determine parameter type from name."""
        if 'weight' in param_name:
            return 'weight'
        elif 'bias' in param_name:
            return 'bias'
        elif any(norm in param_name for norm in ['norm', 'ln', 'bn']):
            return 'norm'
        else:
            return 'other'
    
    def get_strategy_name(self) -> str:
        return "parameter_wise"


class AttentionDisaggregation(DisaggregationStrategy):
    """Specialized disaggregation for attention mechanisms."""
    
    def __init__(self, devices: List[str]):
        super().__init__(devices)
    
    def apply_strategy(self, model: nn.Module) -> nn.Module:
        """Apply attention-specific disaggregation."""
        for name, module in model.named_modules():
            if 'attention' in name.lower() or 'attn' in name.lower():
                # Distribute attention components
                if hasattr(module, 'q_proj'):
                    module.q_proj.to(self.devices[0])
                if hasattr(module, 'k_proj'):
                    module.k_proj.to(self.devices[1 % self.num_devices])
                if hasattr(module, 'v_proj'):
                    module.v_proj.to(self.devices[2 % self.num_devices])
                if hasattr(module, 'o_proj'):
                    module.o_proj.to(self.devices[3 % self.num_devices])
                
                logger.info(f"Attention module {name} disaggregated across devices")
        
        return model
    
    def get_strategy_name(self) -> str:
        return "attention_specific"


class HybridDisaggregation(DisaggregationStrategy):
    """Combine multiple disaggregation strategies."""
    
    def __init__(self, devices: List[str], strategies: List[DisaggregationStrategy]):
        super().__init__(devices)
        self.strategies = strategies
    
    def apply_strategy(self, model: nn.Module) -> nn.Module:
        """Apply multiple disaggregation strategies in sequence."""
        for strategy in self.strategies:
            model = strategy.apply_strategy(model)
            logger.info(f"Applied {strategy.get_strategy_name()} strategy")
        
        return model
    
    def get_strategy_name(self) -> str:
        strategy_names = [s.get_strategy_name() for s in self.strategies]
        return f"hybrid_{'_'.join(strategy_names)}"


class DisaggregationManager:
    """Manager for applying and tracking disaggregation strategies."""
    
    def __init__(self):
        self.strategies: Dict[str, DisaggregationStrategy] = {}
        self.applied_strategies: List[str] = []
    
    def register_strategy(self, name: str, strategy: DisaggregationStrategy):
        """Register a disaggregation strategy."""
        self.strategies[name] = strategy
        logger.info(f"Registered strategy: {name}")
    
    def apply_strategy(self, model: nn.Module, strategy_name: str) -> nn.Module:
        """Apply a registered strategy to the model."""
        if strategy_name not in self.strategies:
            raise ValueError(f"Strategy '{strategy_name}' not found")
        
        strategy = self.strategies[strategy_name]
        model = strategy.apply_strategy(model)
        self.applied_strategies.append(strategy_name)
        
        logger.info(f"Applied strategy: {strategy_name}")
        return model
    
    def get_applied_strategies(self) -> List[str]:
        """Get list of applied strategies."""
        return self.applied_strategies.copy()
    
    def clear_strategies(self):
        """Clear all registered strategies."""
        self.strategies.clear()
        self.applied_strategies.clear()
        logger.info("Cleared all strategies")


def create_default_manager(devices: List[str]) -> DisaggregationManager:
    """Create a manager with default strategies."""
    manager = DisaggregationManager()
    
    # Register default strategies
    manager.register_strategy("layer_wise", LayerWiseDisaggregation(devices))
    manager.register_strategy("parameter_wise", ParameterWiseDisaggregation(devices))
    manager.register_strategy("attention", AttentionDisaggregation(devices))
    
    # Create hybrid strategy
    hybrid = HybridDisaggregation(devices, [
        LayerWiseDisaggregation(devices),
        AttentionDisaggregation(devices)
    ])
    manager.register_strategy("hybrid", hybrid)
    
    return manager 