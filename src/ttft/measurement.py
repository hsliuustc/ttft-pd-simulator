"""
TTFT (Time To First Token) Measurement Module

This module provides tools for measuring and analyzing the time it takes
for Large Language Models to generate their first token under various
parameter disaggregation configurations.
"""

import time
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class TTFTResult:
    """Container for TTFT measurement results."""
    model_name: str
    config_name: str
    ttft_ms: float
    setup_time_ms: float
    total_time_ms: float
    input_length: int
    output_length: int
    device: str
    batch_size: int
    timestamp: float


class TTFTMeasurer:
    """Class for measuring Time To First Token (TTFT) performance."""
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.results: List[TTFTResult] = []
        
    def measure_ttft(self, 
                     model, 
                     input_ids: torch.Tensor,
                     config_name: str = "default",
                     num_runs: int = 5,
                     warmup_runs: int = 2) -> TTFTResult:
        """
        Measure TTFT for a given model and input.
        
        Args:
            model: The language model to test
            input_ids: Input token IDs
            config_name: Name of the configuration being tested
            num_runs: Number of measurement runs
            warmup_runs: Number of warmup runs
            
        Returns:
            TTFTResult with measurement data
        """
        model.eval()
        
        # Warmup runs
        for _ in range(warmup_runs):
            with torch.no_grad():
                _ = model.generate(input_ids, max_new_tokens=1, do_sample=False)
        
        # Measurement runs
        ttft_times = []
        setup_times = []
        total_times = []
        
        for _ in range(num_runs):
            # Measure setup time
            setup_start = time.time()
            model.eval()
            setup_end = time.time()
            setup_time = (setup_end - setup_start) * 1000  # Convert to ms
            
            # Measure generation time
            start_time = time.time()
            with torch.no_grad():
                outputs = model.generate(input_ids, max_new_tokens=1, do_sample=False)
            end_time = time.time()
            
            generation_time = (end_time - start_time) * 1000  # Convert to ms
            total_time = setup_time + generation_time
            
            ttft_times.append(generation_time)
            setup_times.append(setup_time)
            total_times.append(total_time)
        
        # Calculate statistics
        avg_ttft = np.mean(ttft_times)
        avg_setup = np.mean(setup_times)
        avg_total = np.mean(total_times)
        
        result = TTFTResult(
            model_name=model.__class__.__name__,
            config_name=config_name,
            ttft_ms=avg_ttft,
            setup_time_ms=avg_setup,
            total_time_ms=avg_total,
            input_length=input_ids.shape[1],
            output_length=1,
            device=self.device,
            batch_size=input_ids.shape[0],
            timestamp=time.time()
        )
        
        self.results.append(result)
        return result
    
    def compare_configurations(self, results: List[TTFTResult]) -> Dict:
        """Compare TTFT results across different configurations."""
        comparison = {}
        
        for result in results:
            if result.config_name not in comparison:
                comparison[result.config_name] = []
            comparison[result.config_name].append(result.ttft_ms)
        
        # Calculate statistics for each configuration
        stats = {}
        for config, times in comparison.items():
            stats[config] = {
                'mean': np.mean(times),
                'std': np.std(times),
                'min': np.min(times),
                'max': np.max(times),
                'count': len(times)
            }
        
        return stats
    
    def export_results(self, filename: str = "ttft_results.json"):
        """Export results to JSON file."""
        import json
        from datetime import datetime
        
        export_data = []
        for result in self.results:
            export_data.append({
                'model_name': result.model_name,
                'config_name': result.config_name,
                'ttft_ms': result.ttft_ms,
                'setup_time_ms': result.setup_time_ms,
                'total_time_ms': result.total_time_ms,
                'input_length': result.input_length,
                'output_length': result.output_length,
                'device': result.device,
                'batch_size': result.batch_size,
                'timestamp': datetime.fromtimestamp(result.timestamp).isoformat()
            })
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        logger.info(f"Results exported to {filename}")


def create_test_input(batch_size: int = 1, seq_length: int = 128, vocab_size: int = 50257) -> torch.Tensor:
    """Create test input for TTFT measurement."""
    return torch.randint(0, vocab_size, (batch_size, seq_length)).to("cuda" if torch.cuda.is_available() else "cpu") 