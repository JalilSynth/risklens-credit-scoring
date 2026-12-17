# RiskLens

Credit scoring on **Hadoop/Hive**, a classic **WoE scorecard** benchmarked against **LightGBM**, and an
**LLM assistant that explains each credit decision**, evaluated with a test set, automatic faithfulness
checks and an **LLM-as-judge** that is itself validated.

> Status: work in progress. The pipeline runs end to end on synthetic data in CI; results on
> Home Credit Default Risk will be added here once the full run is done. No number in this README
> is written by hand: every figure comes from a file produced by the code.

## Architecture

```mermaid
flowchart LR
  K[Home Credit CSVs<br/>Kaggle] --> H[(HDFS)]
  subgraph Docker
    H --> R[Hive raw<br/>external tables]
    R --> C[Hive curated<br/>ORC, partitioned]
    C --> F[Hive features<br/>delinquency, debt ratios, tenure]
  end
  F --> S[Scorecard<br/>WoE/IV + logistic + PDO points]
  F --> L[LightGBM challenger<br/>+ SHAP]
  S --> SAS[SAS OnDemand<br/>replication]
  S --> FS[Fact sheet<br/>reason codes + SHAP]
  L --> FS
  S --> D[Model documentation]
  D --> RAG[Hybrid retrieval<br/>BM25 + EmbeddingGemma]
  FS --> A[LLM assistant<br/>Qwen3 4B, JSON output]
  RAG --> A
  A --> E[Evaluation<br/>checks + Gemma 4 judge + human sample]
  A --> UI[Streamlit demo]
  E --> UI
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/make_sample_data.py --out data/sample      # or put Home Credit CSVs in data/raw
docker compose -f infra/docker-compose.yml up -d           # HDFS + HiveServer2
scripts/hive_pipeline.sh data/sample                       # raw -> curated -> features
PYTHONPATH=src python -m risklens.train                    # scorecard + LightGBM -> artifacts/
PYTHONPATH=src python -m risklens.modeldoc                 # model documentation (RAG corpus)
streamlit run app/streamlit_app.py
```

## Author

Jalil Muñoz Robles, physicist (UAEMex), data scientist and AI engineer, Mexico City.
[mrjalil.com](https://mrjalil.com) · [GitHub](https://github.com/JalilSynth)
