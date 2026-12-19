# Real-Time Content Moderation Pipeline

Inspired by: Meta, YouTube and TikTok trust-and-safety systems

Normalisation -> rules (PII redaction, threats, spam) -> ML classifier (toxic / threat / spam) -> policy engine (allow / redact / review / block) -> human review queue, plus perceptual-hash matching for known banned images. FastAPI service with audit log and metrics.

## Why this project matters
Platforms cannot read everything and cannot trust fully automatic removal. This project shows the layered design that separates clear cases from uncertain ones, resists simple evasion, protects personal data and records every decision.

## Architecture
![Architecture](docs/Content-Moderation-Pipeline-Architecture.png)

Full documentation: [docs/Content-Moderation-Pipeline-Documentation.pdf](docs/Content-Moderation-Pipeline-Documentation.pdf)

## Tech stack
Python, scikit-learn, Pillow, FastAPI, joblib

## How to run
```bash
pip install -r requirements.txt
python content_moderation_pipeline.py eval --seed 7 --out results.json
python content_moderation_pipeline.py train --out model.joblib
python content_moderation_pipeline.py serve --model model.joblib --port 8000
```
Real data: `python content_moderation_pipeline.py train --csv train.csv --text-col comment_text --labels toxic threat --out model.joblib`

## Results (SYNTHETIC mild templated data, seed 7)
- Policy: 38.3% auto-blocked (precision 1.0), 3.8% sent to review, harmful content missed 0.0%.
- Evasion (short messages, all insult words obfuscated): toxic recall 37.0% without normalisation, 91.0% with it.
- Latency, single thread CPU: p50 0.424 ms, p95 0.546 ms.
- Image hashing survives resize, JPEG, brightness and blur, but not cropping.

**These numbers come from synthetic data and are optimistic.** Known weakness: short safe messages are over-flagged (17-35% depending on seed). Evaluate on real data (for example Jigsaw) before drawing conclusions. The FastAPI app was not run in the build environment; test it locally.

## License
MIT
