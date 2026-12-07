# LLM Degradation Monitor

A monitor for silent LLM-service degradation. It watches relevance, answer length, latency, cost and faithfulness together, judges each topic group (billing, login, privacy, shipping) against its own healthy history, and names the likely cause (model, retrieval or input drift).

Pipeline: context adjustment -> PCA first line (SPE + T2) -> denoising autoencoder second look -> CUSUM slow-decline check -> alert after 3 windows in a row -> exact Shapley attribution -> cause rules + peer check.

## Main files
- `make_data.py`, `scenarios_synthetic.py` - synthetic telemetry and fault scenarios
- `detector.py` - PCA detector, CUSUM, Shapley attribution, cause rules
- `autoencoder.py` - shared denoising autoencoder
- `faithfulness.py` - faithfulness signal
- `evaluate.py`, `evaluate_dataset.py` - evaluation harness
- `rag_corpus.py`, `build_real_traces.py`, `real_test.py` - real small-LLM test (TinyLlama / GPT-2)
- `data/`, `data_real/`, `outputs/` - datasets, recorded answers, results and captured run output
- `*.docx`, `*.pptx`, `*.pdf` - reports, summary and presentation

## Run
```
python evaluate.py
python real_test.py
```
