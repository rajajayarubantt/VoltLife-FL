import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import HfApi, create_repo
from voltlife import config

# --- CONFIGURATION ---
HF_USERNAME = "rubandev"
REPO_NAME = "voltlife-fl-model"
REPO_ID = f"{HF_USERNAME}/{REPO_NAME}"
MODEL_PATH = config.MODELS_DIR / "federated_physics_transformer.pth"

# --- UPLOAD LOGIC ---
api = HfApi()

print(f"Creating repository: {REPO_ID}...")
try:
    create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)
except Exception as e:
    print(f"Repo might already exist: {e}")

print(f"Uploading {MODEL_PATH}...")
api.upload_file(
    path_or_fileobj=str(MODEL_PATH),
    path_in_repo="model.pth",
    repo_id=REPO_ID,
    repo_type="model"
)

print("Uploading config.py...")
api.upload_file(
    path_or_fileobj=str(config.PROJECT_ROOT / "voltlife" / "config.py"),
    path_in_repo="config.py",
    repo_id=REPO_ID,
    repo_type="model"
)

print("Uploading models.py...")
api.upload_file(
    path_or_fileobj=str(config.PROJECT_ROOT / "voltlife" / "models.py"),
    path_in_repo="models.py",
    repo_id=REPO_ID,
    repo_type="model"
)

print("✅ Upload complete! Visit: https://huggingface.co/" + REPO_ID)
