# Contributing

1. Run `python -m pytest tests -q` before every commit; add a test for each new module.
2. Never commit data, model weights trained on credentialed data, or Kaggle/PhysioNet tokens.
3. Never upload PhysioNet-credentialed data (MIMIC-CXR, MIMIC-IV, VinDr full), CheXpert or UK Biobank to Kaggle, Colab, Hugging Face or any LLM API.
4. Every reported number must trace to a run directory in `experiments/` (config, seed, environment, metrics). No hand-entered results in tables or figures.
5. New datasets: add an adapter to `data_pipeline.py` that outputs the unified manifest schema, plus an entry in `configs/datasets.yaml` and `docs/dataset_catalog.xlsx` with its license and access tier.
6. Agents must log every input, tool call and output to the blackboard; an agent that cannot ground a claim in tool output must say so rather than guess.
