# LLM Simulator - TTFT under Parameter Disaggregation

This repository contains research and implementation for studying Time To First Token (TTFT) under Parameter Disaggregation (PD) in Large Language Models.

## Overview

Parameter Disaggregation is a technique that distributes model parameters across multiple devices or nodes, potentially affecting the time it takes for an LLM to generate the first token. This simulator helps analyze and optimize TTFT performance under various PD configurations.

## Research Focus

- **TTFT Analysis**: Measuring and optimizing time to first token generation
- **Parameter Disaggregation**: Studying how parameter distribution affects performance
- **Performance Optimization**: Identifying bottlenecks and optimization strategies
- **Scalability Studies**: Understanding TTFT behavior at different scales

## Features

- TTFT measurement and analysis tools
- Parameter disaggregation simulation
- Performance benchmarking
- Visualization of results
- Configuration management for different PD setups

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch
- CUDA (for GPU acceleration)

### Installation

```bash
git clone https://github.com/hsliuustc/llm-simulator.git
cd llm-simulator
pip install -r requirements.txt
```

### Usage

```bash
python main.py --config configs/ttft_pd_config.yaml
```

## Project Structure

```
llm-simulator/
├── src/
│   ├── models/          # LLM model implementations
│   ├── disaggregation/  # PD algorithms and strategies
│   ├── ttft/           # TTFT measurement tools
│   └── utils/          # Utility functions
├── configs/            # Configuration files
├── experiments/        # Experiment scripts and results
├── docs/              # Documentation
└── tests/             # Unit tests
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{llm-simulator-ttft-pd,
  title={TTFT Analysis under Parameter Disaggregation},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
```

## Contact

- Email: your.email@example.com
- GitHub: [@hsliuustc](https://github.com/hsliuustc)
