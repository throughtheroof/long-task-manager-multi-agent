# LongHorizon: AI That Solves Complex Tasks Over Days, Not Minutes

> **TL;DR:** An evolutionary AI framework that treats long-horizon engineering problems like a genetic algorithm—creating teams of AI agents that iterate, compete, and improve solutions over hours or days.

![LongHorizon Architecture](https://miro.medium.com/v2/resize:fit:3100/format:webp/1*EHB79ltAiPOWdCPUgEwcHQ.png)

---

## 📋 Quick Navigation

- [What Problem Does This Solve?](#what-problem-does-this-solve)
- [Why This Approach Works](#why-this-approach-works)
- [What Makes It Special](#what-makes-it-special)
- [How It's Organized](#how-its-organized)
- [Quick Start Guide](#quick-start-guide)
  - [What You'll Need](#what-youll-need)
  - [Setting It Up](#setting-it-up)
  - [Making It Your Own](#making-it-your-own)
- [Running Experiments](#running-experiments)
  - [Via Command Line](#via-command-line)
  - [In Your Python Code](#in-your-python-code)
- [Understanding the Config File](#understanding-the-config-file)
- [Under the Hood](#under-the-hood)
  - [Smart Model Selection with Ensembles](#smart-model-selection-with-ensembles)
  - [Keeping Solutions Diverse: MAP-Elites & Islands](#keeping-solutions-diverse-map-elites--islands)
  - [Efficient Testing: The Evaluation Cascade](#efficient-testing-the-evaluation-cascade)
  - [Learning From the Internet: Auto Research](#learning-from-the-internet-auto-research)
  - [Treating Prompts Like Code](#treating-prompts-like-code)
- [Want to Help?](#want-to-help)

---

## What Problem Does This Solve?

Modern AI models can reason for hours, but getting them to reliably work on complex tasks over multiple days? That's a different beast. **LongHorizon** tackles this challenge head-on by building an evolutionary system around your AI agents.

Think of tasks that can't be solved with a single prompt: optimizing GPU kernels, refactoring large codebases, or finding novel algorithm implementations. These are **long-horizon tasks**, and they need more than just a better prompt—they need a systematic approach.

Inspired by Google's AlphaEvolve, we've built a framework that creates competing "populations" of solutions, letting them evolve toward better answers through controlled mutation and selection.

## Why This Approach Works

Instead of hoping a single AI call gets everything right, LongHorizon uses proven algorithmic techniques:

-   **MAP-Elites** keeps a diverse portfolio of solutions (fastest, most readable, most novel) instead of converging on one "good enough" answer too early
-   **Island Model Evolution** runs multiple populations in parallel with occasional cross-pollination, preventing the system from getting stuck in local optima
-   **Multi-Stage Evaluation** fails fast on bad solutions using cheap tests first, saving expensive compute for promising candidates
-   **Stateful Memory** remembers everything across runs—execution traces, performance data, and learned patterns
-   **Autonomous Research** lets agents search the web and read documentation before they start coding

## What Makes It Special

**🔧 Mix-and-Match AI Models**  
Combine cheap/fast models with expensive/smart ones using weighted sampling. Get the best of both worlds.

**🏝️ Parallel Evolution**  
Multiple isolated populations evolve simultaneously, sharing discoveries periodically to maintain diversity.

**🗺️ Niche Preservation**  
MAP-Elites ensures you don't just find *a* solution—you find the best solution for different criteria.

**⚡ Smart Evaluation**  
Multi-stage cascade testing kills bad candidates early, dramatically reducing compute costs.

**👁️ Visual Intelligence**  
Computer-use capabilities let agents evaluate GUIs, plots, and other visual outputs.

**🔍 Web Research Built-In**  
The "SOTA Hunter" agent autonomously researches cutting-edge solutions online before evolution begins.

**📝 Diff-Based Evolution**  
Evolve code via precise `SEARCH/REPLACE` blocks instead of full rewrites—massively reduces token usage.

**💾 Checkpoint & Resume**  
Stop and restart multi-day runs without losing progress.

**📊 Complete Tracing**  
Every evolutionary step gets logged (parent, child, prompt, metrics) to JSONL for deep analysis.

**🐳 Ready to Deploy**  
Includes `Dockerfile` for seamless deployment locally or in the cloud.

## How It's Organized

Clean, modular architecture makes the system easy to understand and extend:

```
longhorizon/
├── api.py                          # Library interface for integrating LongHorizon
├── cli.py                          # Terminal-based interface
├── config.py                       # Config parsing and validation
├── Dockerfile                      # Containerization setup
├── longhorizon-run.py              # Main entry point
├── pyproject.toml                  # Dependencies and metadata
│
├── configs/
│   └── default_config.yaml         # Default configuration template
│
├── core/
│   ├── controller.py               # Main evolutionary loop orchestrator
│   ├── researcher.py               # Web research agent (SOTA Hunter)
│   └── iteration.py                # Single evolution step logic
│
├── data/
│   ├── database.py                 # Evolutionary memory (MAP-Elites, Islands)
│   └── evolution_trace.py          # Logging and trace export
│
├── evaluation/
│   ├── evaluator.py                # Evaluation cascade coordinator
│   ├── visual_evaluator.py         # Visual QA with multimodal models
│   └── novelty_judge.py            # Diversity/novelty scoring
│
├── llm/
│   ├── base.py                     # Provider-agnostic LLM interface
│   ├── ensemble.py                 # Multi-model weighted sampling
│   └── openai.py                   # OpenAI-compatible client
│
├── prompts/
│   └── defaults/                   # Prompt templates and fragments
│
└── utils/
    ├── async_utils.py              # Concurrency helpers
    └── code_utils.py               # Code parsing utilities
```

## Quick Start Guide

### What You'll Need

-   Python 3.10 or newer
-   Git installed on your machine
-   API key from an OpenAI-compatible provider (OpenAI, Gemini, Groq, Together, etc.)

### Setting It Up

**Step 1: Get the code**
```bash
git clone https://github.com/throughtheroof/ai-long-task.git
cd ai-long-task
```

**Step 2: Install dependencies**
```bash
pip install -e .
```

**Step 3 (Optional): Install dev tools**
```bash
pip install -e ".[dev]"
```

### Making It Your Own

**Configure API keys:**  
Create a `.env` file in the project root:
```env
# OpenAI models
OPENAI_API_KEY="sk-..."

# Gemini models (via OpenAI-compatible endpoint)
GEMINI_API_KEY="..."

# Optional: separate embedding API key
OPENAI_EMBEDDING_API_KEY="sk-..."
```

**Customize settings:**  
Copy and modify the default config to create your own experiment:
```bash
cp longhorizon/configs/default_config.yaml my_experiment_config.yaml
```

Edit `my_experiment_config.yaml` to tune models, evolution parameters, and more.

## Running Experiments

### Via Command Line

The CLI is your main tool for running full evolutionary experiments.

**Basic command structure:**
```bash
longhorizon-run <initial_program> <evaluation_file> [options]
```

**Real example: GPU kernel optimization**

Run the MLX kernel example included in the repo:

```bash
longhorizon-run \
    examples/mlx_problem/initial_program.py \
    examples/mlx_problem/evaluator.py \
    --config examples/mlx_problem/config.yaml \
    --output mlx_optimization_run
```

**What each part does:**
-   `initial_program.py`: Your baseline code to improve
-   `evaluator.py`: How to test and score solutions
-   `--config config.yaml`: Evolution settings (models, strategies, etc.)
-   `--output mlx_optimization_run`: Where results get saved

**Resume interrupted runs:**

Got interrupted? Pick up where you left off:
```bash
longhorizon-run \
    examples/mlx_problem/initial_program.py \
    examples/mlx_problem/evaluator.py \
    --config examples/mlx_problem/config.yaml \
    --output mlx_optimization_run \
    --checkpoint mlx_optimization_run/checkpoints/checkpoint_100
```

### In Your Python Code

Integrate LongHorizon directly into your projects using the high-level API.

**Example 1: Evolving arbitrary code**

```python
from longhorizon.api import evolve_code, EvolutionResult

# Your starting point
initial_code = """
def slow_sort(arr):
    # EVOLVE-BLOCK-START
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr
    # EVOLVE-BLOCK-END
"""

# How to evaluate solutions
def sorting_evaluator(program_path: str):
    import importlib.util
    import random
    
    # Load the evolved version
    spec = importlib.util.spec_from_file_location("evolved_module", program_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    # Test it
    test_data = [random.randint(0, 1000) for _ in range(100)]
    expected = sorted(test_data.copy())
    
    try:
        result = module.slow_sort(test_data.copy())
        correctness = 1.0 if result == expected else 0.0
    except Exception:
        correctness = 0.0
        
    return {"score": correctness}

# Let it evolve!
result: EvolutionResult = evolve_code(
    initial_code=initial_code,
    evaluator=sorting_evaluator,
    iterations=50
)

print(f"Evolution complete! Best score: {result.best_score}")
print("--- Best Code ---")
print(result.best_code)
```

**Example 2: Evolving a specific function with tests**

```python
from longhorizon.api import evolve_function

# Function to optimize
def add(a, b):
    return a + b

# Test cases to guide evolution
test_cases = [
    ((2, 3), 5),
    ((-1, 1), 0),
    ((100, 200), 300)
]

# Run evolution
result = evolve_function(
    func=add,
    test_cases=test_cases,
    iterations=100
)

print(f"Best score (test pass rate): {result.best_score}")
print("--- Evolved Function ---")
print(result.best_code)
```

## Understanding the Config File

Everything LongHorizon does is controlled through a single YAML config. Check out `longhorizon/configs/default_config.yaml` for the fully-commented reference. Here's what matters:

**`llm` section**: Configure your model ensembles
-   `models`: List of code generation models with weights
-   `evaluator_models`: Separate models for judging solutions
-   `api_base` / `api_key`: Connection details (or use `${ENV_VAR}`)
-   `temperature`, `timeout`, `retries`: Generation parameters

**`database` section**: Control the evolutionary strategy
-   `population_size`: How many programs to maintain
-   `num_islands`: Number of parallel populations
-   `migration_interval`: How often islands share solutions
-   `feature_dimensions`: Axes for MAP-Elites grid (e.g., `["complexity", "diversity"]`)

**`evaluator` section**: Set up the testing pipeline
-   `timeout`: Max evaluation time per program
-   `parallel_evaluations`: Concurrent evaluation count
-   `cascade_evaluation`: Enable multi-stage testing
-   `cascade_thresholds`: Score requirements for each stage

**`browser_use` / `computer_use` sections**: Advanced agent capabilities
-   `enabled`: Turn on research or visual QA
-   `model`: Which multimodal model to use (e.g., `gpt-4o`)

## Under the Hood

### Smart Model Selection with Ensembles

The `llm/` module provides resilient, provider-agnostic model access:

-   **`llm.base.LLMInterface`**: Abstract base ensuring core logic works with any provider
-   **`llm.openai.OpenAILLM`**: Handles OpenAI-compatible APIs with timeouts, retries, and special handling for different model types
-   **`llm.ensemble.LLMEnsemble`**: Weighted random sampling across models—use cheap models for exploration, expensive ones for refinement

### Keeping Solutions Diverse: MAP-Elites & Islands

The `data/database.py` module is where solutions live and compete:

-   **Island Model**: Partitions population into isolated groups that evolve independently, with periodic migration sharing the best between them
-   **MAP-Elites**: Maintains a feature map grid, keeping the best solution for *each niche* (e.g., fastest, most readable, most novel) rather than just one global best

### Efficient Testing: The Evaluation Cascade

The `evaluation/evaluator.py` module implements smart, multi-modal fitness functions:

-   **Cascade Evaluation**: Run cheap tests first, only proceeding to expensive tests if earlier stages pass thresholds
-   **LLM-as-a-Judge**: Uses separate model ensembles to grade qualitative aspects like readability
-   **Visual QA**: Multimodal models evaluate visual outputs (UIs, plots) via `visual_evaluator.py`

### Learning From the Internet: Auto Research

The `core/researcher.py` module gives the system ability to learn before acting:

-   `ResearchAgent` controls a headless browser via `browser-use` library
-   Before evolution starts, the controller can trigger a research phase
-   Agent searches GitHub, arXiv, and other sources for state-of-the-art info
-   Findings get injected into system prompts, priming evolution with cutting-edge knowledge

### Treating Prompts Like Code

The `prompts/` directory makes prompts first-class infrastructure:

-   **`prompts.templates.TemplateManager`**: Loads prompts from `.txt` and `.json` files, allowing edits without code changes
-   **`prompts.sampler.PromptSampler`**: Dynamically builds final prompts by injecting:
    -   Performance metrics and feedback from previous attempts
    -   Evolution history snippets showing past failures and successes
    -   Inspiration from diverse solutions across islands
    -   Error traces and debugging artifacts

## Want to Help?

We welcome contributions! Whether you're improving algorithms, adding LLM provider support, or squashing bugs, we'd love your input.

**How to contribute:**

1.  Fork this repository
2.  Create a feature branch for your changes
3.  Make your edits and verify tests pass
4.  Submit a pull request with a clear description

For major architectural changes, please open an issue first to discuss the approach.

---

**Built with ❤️ for the long-horizon AI community**
