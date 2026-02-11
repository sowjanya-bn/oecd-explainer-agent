# OECD Explainer Reasoning Agent

A small, traceable AI system that answers questions using OECD policy
explainers and produces a structured Decision Card showing evidence,
confidence, and limits.

This project is built as a focused demo for an AI hackathon.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 app/prototype.py
```


aws sts assume-role \
  --role-arn arn:aws:iam::<ACCOUNT_ID>:role/bedrock-shortterm-role \
  --role-session-name bedrock-session
