"""
Modal H100 GPU training for the canine limb predictor.
Uploads kinematic data, trains on H100, downloads model.
"""
import sys
import json
import glob
import numpy as np
from pathlib import Path

import modal

modal.enable_output()

app = modal.App("canine-limb-predictor")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .run_commands(
        "pip install --upgrade pip",
        "pip install numpy==1.26.4",
        "pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121",
        "pip install scikit-learn==1.4.1",
    )
)

BASE = Path.home() / "canine-biomechanics"
KINEMATICS_DIR = BASE / "outputs" / "kinematics"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_KEYPOINTS = [
    "left_shoulder", "left_elbow", "left_front_paw",
    "left_hip", "left_stifle", "left_hock", "left_rear_paw",
    "right_hip", "right_stifle", "right_hock", "right_rear_paw",
    "snout", "tail_base",
]
TARGET_KEYPOINTS = [
    "right_shoulder", "right_elbow", "right_front_paw",
]
SEQUENCE_LENGTH = 15
INPUT_DIM = len(INPUT_KEYPOINTS) * 2
TARGET_DIM = len(TARGET_KEYPOINTS) * 2


def prepare_data():
    """Load and prepare training sequences from kinematic JSONs."""
    json_files = sorted(glob.glob(str(KINEMATICS_DIR / "*.json")))
    all_sequences = []
    all_targets = []
    stats = []

    for json_path in json_files:
        with open(json_path) as f:
            data = json.load(f)

        frames = data.get("frames", [])
        valid_frames = []

        for frame in frames:
            inp = []
            for kp in INPUT_KEYPOINTS:
                pos = frame.get(kp)
                if pos:
                    inp.extend([float(pos[0]), float(pos[1])])
                else:
                    inp.extend([0.5, 0.5])

            tgt = []
            for kp in TARGET_KEYPOINTS:
                pos = frame.get(kp)
                if pos:
                    tgt.extend([float(pos[0]), float(pos[1])])
                else:
                    tgt.extend([0.5, 0.5])

            valid_frames.append((inp, tgt))

        if len(valid_frames) < SEQUENCE_LENGTH + 1:
            continue

        seqs = 0
        for i in range(len(valid_frames) - SEQUENCE_LENGTH):
            seq = [valid_frames[j][0] for j in range(i, i + SEQUENCE_LENGTH)]
            target = valid_frames[i + SEQUENCE_LENGTH][1]
            all_sequences.append(seq)
            all_targets.append(target)
            seqs += 1

        stats.append((Path(json_path).name, len(valid_frames), seqs))

    X = np.array(all_sequences, dtype=np.float32)
    y = np.array(all_targets, dtype=np.float32)

    print(f"Prepared {len(X)} sequences from {len(stats)} files")
    return X, y, stats


@app.function(
    image=image,
    gpu="H100",
    timeout=1800,
    memory=16384,
)
def train_on_gpu(
    X_train: list,
    y_train: list,
    X_val: list,
    y_val: list,
    config: dict
) -> dict:
    """Train LSTM limb predictor on H100 GPU."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    import numpy as np

    input_dim = config["input_dim"]
    target_dim = config["target_dim"]
    sequence_length = config["sequence_length"]
    epochs = config.get("epochs", 200)
    batch_size = config.get("batch_size", 64)
    lr = config.get("lr", 0.001)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")

    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)

    dataset = TensorDataset(X_train_t, y_train_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=False)

    class LimbPredictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm1 = nn.LSTM(input_dim, 256, batch_first=True, dropout=0.3, num_layers=2)
            self.lstm2 = nn.LSTM(256, 128, batch_first=True, dropout=0.2)
            self.attention = nn.MultiheadAttention(128, num_heads=8, batch_first=True)
            self.fc1 = nn.Linear(128, 64)
            self.fc2 = nn.Linear(64, 32)
            self.fc3 = nn.Linear(32, target_dim)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(0.2)
            self.bn1 = nn.BatchNorm1d(64)

        def forward(self, x):
            out, _ = self.lstm1(x)
            out, _ = self.lstm2(out)
            out, _ = self.attention(out, out, out)
            out = out[:, -1, :]
            out = self.relu(self.fc1(out))
            out = self.bn1(out)
            out = self.dropout(out)
            out = self.relu(self.fc2(out))
            out = self.fc3(out)
            return out

    model = LimbPredictor().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    PATIENCE = 20
    train_losses = []
    val_losses = []

    print(f"\nStarting training: {epochs} epochs | batch={batch_size} | lr={lr}")
    print(f"Train: {len(X_train)} | Val: {len(X_val)} sequences\n")

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(loader)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()

        train_losses.append(float(train_loss))
        val_losses.append(float(val_loss))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().numpy().tolist() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (epoch + 1) % 20 == 0:
            pixel_err = np.sqrt(val_loss) * 100
            print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f} | Best: {best_val_loss:.6f} | ~{pixel_err:.1f}% err")

        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

    pixel_error = float(np.sqrt(best_val_loss) * 100)
    print(f"\nTraining complete!")
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Joint prediction error: {pixel_error:.1f}% of frame")

    return {
        "best_val_loss": float(best_val_loss),
        "pixel_error_pct": pixel_error,
        "epochs_trained": len(train_losses),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_state": best_state,
        "model_config": {
            "input_dim": input_dim,
            "target_dim": target_dim,
            "sequence_length": sequence_length,
            "input_keypoints": config["input_keypoints"],
            "target_keypoints": config["target_keypoints"],
            "architecture": "LSTM_2layer_attention",
            "description": "Canine right front limb predictor — pre-amputation baseline",
            "subject": "Golden Retriever — distal radius OSA — right front affected",
        }
    }


def save_model(result: dict):
    """Save model weights and metadata locally."""
    import torch
    import torch.nn as nn

    config = result["model_config"]
    input_dim = config["input_dim"]
    target_dim = config["target_dim"]

    class LimbPredictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm1 = nn.LSTM(input_dim, 256, batch_first=True, dropout=0.3, num_layers=2)
            self.lstm2 = nn.LSTM(256, 128, batch_first=True, dropout=0.2)
            self.attention = nn.MultiheadAttention(128, num_heads=8, batch_first=True)
            self.fc1 = nn.Linear(128, 64)
            self.fc2 = nn.Linear(64, 32)
            self.fc3 = nn.Linear(32, target_dim)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(0.2)
            self.bn1 = nn.BatchNorm1d(64)

        def forward(self, x):
            out, _ = self.lstm1(x)
            out, _ = self.lstm2(out)
            out, _ = self.attention(out, out, out)
            out = out[:, -1, :]
            out = self.relu(self.fc1(out))
            out = self.bn1(out)
            out = self.dropout(out)
            out = self.relu(self.fc2(out))
            out = self.fc3(out)
            return out

    model = LimbPredictor()
    state = {k: torch.tensor(v) for k, v in result["best_state"].items()}
    model.load_state_dict(state)

    save_path = MODELS_DIR / "limb_predictor_h100.pt"
    torch.save({
        "model_state": model.state_dict(),
        **config,
        "best_val_loss": result["best_val_loss"],
        "pixel_error_pct": result["pixel_error_pct"],
        "epochs_trained": result["epochs_trained"],
    }, save_path)

    history_path = MODELS_DIR / "training_history_h100.json"
    with open(history_path, "w") as f:
        json.dump({
            "train_losses": result["train_losses"],
            "val_losses": result["val_losses"],
            "best_val_loss": result["best_val_loss"],
            "pixel_error_pct": result["pixel_error_pct"],
            "epochs_trained": result["epochs_trained"],
            "model_config": config,
        }, f, indent=2)

    print(f"  Model saved: {save_path}")
    print(f"  History saved: {history_path}")
    return save_path


def run():
    print("\n🐕 CANINE LIMB PREDICTOR — H100 TRAINING")
    print("=" * 60)
    print(f"Architecture: 2-layer LSTM + Multi-head Attention")
    print(f"Task: Given {len(INPUT_KEYPOINTS)} input joints → predict {len(TARGET_KEYPOINTS)} right front joints")
    print(f"Sequence length: {SEQUENCE_LENGTH} frames of context")
    print(f"GPU: H100\n")

    X, y, stats = prepare_data()

    if len(X) == 0:
        print("❌ No training data found")
        return

    split = int(len(X) * 0.85)
    indices = np.random.permutation(len(X))
    train_idx, val_idx = indices[:split], indices[split:]

    X_train = X[train_idx].tolist()
    y_train = y[train_idx].tolist()
    X_val = X[val_idx].tolist()
    y_val = y[val_idx].tolist()

    print(f"Total sequences: {len(X)}")
    print(f"Train: {len(X_train)} | Val: {len(X_val)}\n")

    config = {
        "input_dim": INPUT_DIM,
        "target_dim": TARGET_DIM,
        "sequence_length": SEQUENCE_LENGTH,
        "input_keypoints": INPUT_KEYPOINTS,
        "target_keypoints": TARGET_KEYPOINTS,
        "epochs": 300,
        "batch_size": 128,
        "lr": 0.001,
    }

    print("🚀 Submitting to Modal H100...")
    modal.enable_output()

    with app.run():
        result = train_on_gpu.remote(X_train, y_train, X_val, y_val, config)

    print(f"\n📊 TRAINING RESULTS")
    print(f"=" * 60)
    print(f"  Epochs trained: {result['epochs_trained']}")
    print(f"  Best val loss: {result['best_val_loss']:.6f}")
    print(f"  Joint prediction error: {result['pixel_error_pct']:.1f}% of frame width")

    if result['pixel_error_pct'] < 5:
        verdict = "✅ Excellent — suitable for prosthetic controller research"
    elif result['pixel_error_pct'] < 10:
        verdict = "✅ Good — useful baseline, improve with DeepLabCut keypoints"
    elif result['pixel_error_pct'] < 20:
        verdict = "⚠️  Marginal — usable proof of concept, needs better keypoints"
    else:
        verdict = "❌ Poor — needs DeepLabCut real keypoints to improve"

    print(f"  Verdict: {verdict}")

    print(f"\n💾 Saving model locally...")
    save_model(result)

    print(f"\n✅ Complete")
    print(f"   Model: {MODELS_DIR}/limb_predictor_h100.pt")
    print(f"   This model predicts right front leg position from three-leg input")
    print(f"   Next: collect post-amputation data and fine-tune for real prosthetic use")


if __name__ == "__main__":
    run()
