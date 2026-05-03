# Backend Dataset Directory

Place backend datasets in this directory.

The API reports readiness at `GET /dataset/status`.

Policy:
- Minimum total dataset size: 500 MB
- Maximum total dataset size: 800 MB

Large data files should stay out of git and be managed through object storage,
DVC, or another dataset artifact system.
