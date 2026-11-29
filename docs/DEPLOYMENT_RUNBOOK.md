# FDE 企业私有化部署与运维手册 (Deployment & Ops Runbook)

## 1. 容器化与 Kubernetes 部署
```bash
docker build -t rag-private-knowledge-base:latest .
kubectl apply -f k8s/deployment.yaml
```

## 2. 评测与安全回归
- 30 题全链路评测见 `eval/REPORT.md` 与 `eval/run_eval.py`。
- API 安全护栏回归：`python -m pytest -q tests/`。
