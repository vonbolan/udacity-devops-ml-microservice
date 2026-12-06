# ML Microservice (Kubernetes)

![Udacity](https://img.shields.io/badge/Udacity-02B3E4?style=flat-square&logo=udacity&logoColor=white)
![Cloud DevOps](https://img.shields.io/badge/Nanodegree-Cloud_DevOps-02B3E4?style=flat-square)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=flat-square&logo=kubernetes&logoColor=white)

> **Udacity Cloud DevOps Engineer Nanodegree** -- ML Microservice

Containerized Flask ML microservice with Docker and Kubernetes deployment, serving housing price predictions via scikit-learn.

---

## Key Concepts

- Docker containerization of ML models
- Kubernetes pod deployment
- Flask REST API for predictions
- CircleCI CI/CD pipeline
- Container orchestration

---

## Getting Started

The service uses Python 3.12. The shipped model is the original fitted regressor exported to compressed JSON (400 trees); it is not retrained and is no longer loaded with pickle. Source model: Git blob `e0174c620a396bdf195de1683f2bae1a60a9fea7`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -q test_model_runtime
python app.py              # Run locally
./run_docker.sh            # Run in Docker
./run_kubernetes.sh        # Deploy to K8s
```

---

## License

MIT
