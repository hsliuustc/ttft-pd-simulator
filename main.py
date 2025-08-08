#!/usr/bin/env python3
"""
LLM Simulator - Main Entry Point

This script provides the main interface for running TTFT experiments
under parameter disaggregation configurations.
"""

import argparse
import logging
import yaml
import torch
from pathlib import Path
from typing import Dict, Any

from src.ttft.measurement import TTFTMeasurer, create_test_input
from src.disaggregation.strategies import create_default_manager


def setup_logging(config: Dict[str, Any]) -> None:
    """Setup logging configuration."""
    log_config = config.get('logging', {})
    level = getattr(logging, log_config.get('level', 'INFO'))
    
    # Create logs directory if it doesn't exist
    log_file = log_config.get('log_file', 'experiments/logs/ttft_experiment.log')
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler() if log_config.get('console_output', True) else logging.NullHandler()
        ]
    )


def load_model(model_config: Dict[str, Any]):
    """Load the specified model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    model_name = model_config.get('name', 'gpt2-medium')
    device = model_config.get('device', 'auto')
    precision = model_config.get('precision', 'fp16')
    
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    logging.info(f"Loading model: {model_name} on {device}")
    
    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Set precision
    if precision == 'fp16':
        model = model.half()
    elif precision == 'bf16':
        model = model.bfloat16()
    
    # Move to device
    model = model.to(device)
    
    # Set pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer


def run_ttft_experiment(config: Dict[str, Any]) -> None:
    """Run TTFT experiments with parameter disaggregation."""
    logging.info("Starting TTFT experiment with parameter disaggregation")
    
    # Setup
    setup_logging(config)
    model, tokenizer = load_model(config.get('model', {}))
    
    # Initialize TTFT measurer
    device = config.get('model', {}).get('device', 'auto')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    measurer = TTFTMeasurer(device=device)
    
    # Initialize disaggregation manager
    disaggregation_config = config.get('disaggregation', {})
    devices = disaggregation_config.get('devices', ['cuda:0'])
    manager = create_default_manager(devices)
    
    # Get experiment parameters
    ttft_config = config.get('ttft', {})
    batch_sizes = ttft_config.get('batch_sizes', [1])
    input_lengths = ttft_config.get('input_lengths', [128])
    strategies = disaggregation_config.get('strategies', ['layer_wise'])
    
    results = []
    
    # Run experiments for each strategy
    for strategy_name in strategies:
        logging.info(f"Testing strategy: {strategy_name}")
        
        # Apply disaggregation strategy
        if disaggregation_config.get('enabled', True):
            model = manager.apply_strategy(model, strategy_name)
        
        # Test different configurations
        for batch_size in batch_sizes:
            for input_length in input_lengths:
                logging.info(f"Testing batch_size={batch_size}, input_length={input_length}")
                
                # Create test input
                input_ids = create_test_input(
                    batch_size=batch_size,
                    seq_length=input_length,
                    vocab_size=config.get('input', {}).get('vocab_size', 50257)
                )
                
                # Measure TTFT
                result = measurer.measure_ttft(
                    model=model,
                    input_ids=input_ids,
                    config_name=f"{strategy_name}_bs{batch_size}_len{input_length}",
                    num_runs=ttft_config.get('num_runs', 5),
                    warmup_runs=ttft_config.get('warmup_runs', 2)
                )
                
                results.append(result)
                logging.info(f"TTFT: {result.ttft_ms:.2f}ms")
    
    # Export results
    output_config = config.get('output', {})
    if output_config.get('save_results', True):
        results_dir = Path(output_config.get('results_dir', 'experiments/results'))
        results_dir.mkdir(parents=True, exist_ok=True)
        
        export_format = output_config.get('export_format', 'json')
        filename = results_dir / f"ttft_results.{export_format}"
        measurer.export_results(str(filename))
    
    # Print summary
    print("\n=== TTFT Experiment Summary ===")
    for result in results:
        print(f"{result.config_name}: {result.ttft_ms:.2f}ms")
    
    logging.info("TTFT experiment completed")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="LLM Simulator - TTFT under Parameter Disaggregation")
    parser.add_argument('--config', type=str, default='configs/ttft_pd_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--experiment', type=str, default=None,
                       help='Experiment name override')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override experiment name if provided
    if args.experiment:
        config['experiment']['name'] = args.experiment
    
    # Run experiment
    run_ttft_experiment(config)


if __name__ == "__main__":
    main() 