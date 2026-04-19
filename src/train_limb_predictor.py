"""
Canine Limb Predictor — LSTM model trained on pre-amputation gait data.
Given positions of left front + both rear legs at frame T,
predicts what the right front leg (affected/amputated) should be doing.

This is the seed model for the prosthetic controller.
"""
import sys
import json
import glob
import numpy as np
from pathlib import Path

BASE = Path.home() / "canine-biomechanics"
KINEMATICS_DIR = BASE / "outputs" / "kinematics"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Keypoints used as INPUT (three healthy legs + spine)
INPUT_KEYPOINTS = [
    "left_shoulder", "left_elbow", "left_front_paw",        # Left front
    "left_hip", "left_stifle", "left_hock", "left_rear_paw", # Left rear
    "right_hip", "right_stifle", "right_hock", "right_rear_paw",  # Right rear
    "snout", "tail_base",                                     # Spine reference
]

# Keypoints to PREDICT (affected right front leg)
TARGET_KEYPOINTS = [
    "right_shoulder", "right_elbow", "right_front_paw",
]

SEQUENCE_LENGTH = 10  # frames of context
INPUT_DIM = len(INPUT_KEYPOINTS) * 2   # x,y per keypoint
TARGET_DIM = len(TARGET_KEYPOINTS) * 2  # x,y per keypoint


def load_sequences():
    """Load all kinematic JSON files and extract training sequences."""
    all_sequences = []
    all_targets = []
    file_stats = []

    json_files = sorted(glob.glob(str(KINEMATICS_DIR / "*.json")))
    print(f"Loading {len(json_files)} kinematic files...")

    for json_path in json_files:
        with open(json_path) as f:
            data = json.load(f)

        frames = data.get("frames", [])
        if len(frames) < SEQUENCE_LENGTH + 1:
            continue

        valid_frames = []
        for frame in frames:
            # Check if frame has enough keypoints
            input_complete = all(frame.get(kp) is not None for kp in INPUT_KEYPOINTS[:6])
            target_complete = all(frame.get(kp) is not None for kp in TARGET_KEYPOINTS)

            if input_complete and target_complete:
                inp = []
                for kp in INPUT_KEYPOINTS:
                    pos = frame.get(kp)
                    if pos:
                        inp.extend([float(pos[0]), float(pos[1])])
                    else:
                        inp.extend([0.5, 0.5])  # center placeholder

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

        # Create sliding window sequences
        seqs_from_file = 0
        for i in range(len(valid_frames) - SEQUENCE_LENGTH):
            seq = [valid_frames[j][0] for j in range(i, i + SEQUENCE_LENGTH)]
            target = valid_frames[i + SEQUENCE_LENGTH][1]
            all_sequences.append(seq)
            all_targets.append(target)
            seqs_from_file += 1

        file_stats.append((Path(json_path).name, len(valid_frames), seqs_from_file))

    print(f"\nData loaded:")
    for name, frames, seqs in file_stats:
        print(f"  {name}: {frames} valid frames → {seqs} sequences")

    return np.array(all_sequences, dtype=np.float32), np.array(all_targets, dtype=np.float32)


def build_model(input_dim, target_dim, sequence_length):
    """Build LSTM limb predictor model."""
    try:
        import torch
        import torch.nn as nn

        class LimbPredictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm1 = nn.LSTM(input_dim, 128, batch_first=True, dropout=0.2)
                self.lstm2 = nn.LSTM(128, 64, batch_first=True, dropout=0.2)
                self.fc1 = nn.Linear(64, 32)
                self.fc2 = nn.Linear(32, target_dim)
                self.relu = nn.ReLU()
                self.dropout = nn.Dropout(0.2)

            def forward(self, x):
                out, _ = self.lstm1(x)
                out, _ = self.lstm2(out)
                out = out[:, -1, :]  # Last timestep
                out = self.relu(self.fc1(out))
                out = self.dropout(out)
                out = self.fc2(out)
                return out

        return LimbPredictor()

    except ImportError:
        print("PyTorch not available — using numpy-based linear model")
        return None


def train_pytorch(X, y):
    """Train LSTM model with PyTorch."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    print(f"\n🧠 Training LSTM Limb Predictor")
    print(f"   Input: {X.shape} | Target: {y.shape}")
    print(f"   Sequence length: {SEQUENCE_LENGTH} frames")
    print(f"   Input keypoints: {len(INPUT_KEYPOINTS)} joints × 2 = {INPUT_DIM} dims")
    print(f"   Target keypoints: {len(TARGET_KEYPOINTS)} joints × 2 = {TARGET_DIM} dims")

    # Split train/val
    split = int(len(X) * 0.85)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    print(f"   Train: {len(X_train)} sequences | Val: {len(X_val)} sequences\n")

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val)

    dataset = TensorDataset(X_train_t, y_train_t)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = build_model(INPUT_DIM, TARGET_DIM, SEQUENCE_LENGTH)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_loss = float('inf')
    patience_counter = 0
    PATIENCE = 15
    EPOCHS = 100

    train_losses = []
    val_losses = []

    for epoch in range(EPOCHS):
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

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()

        scheduler.step(val_loss)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'model_state': model.state_dict(),
                'input_dim': INPUT_DIM,
                'target_dim': TARGET_DIM,
                'sequence_length': SEQUENCE_LENGTH,
                'input_keypoints': INPUT_KEYPOINTS,
                'target_keypoints': TARGET_KEYPOINTS,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'epoch': epoch,
                'description': 'Canine right front limb predictor — pre-amputation baseline',
                'subject': 'Golden Retriever — distal radius OSA — right front affected',
            }, MODELS_DIR / "limb_predictor_best.pt")
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{EPOCHS} | Train: {train_loss:.6f} | Val: {val_loss:.6f} | Best: {best_val_loss:.6f}")

        if patience_counter >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch+1}")
            break

    # Final evaluation
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t)
        final_mse = criterion(val_pred, y_val_t).item()
        # Convert to pixel error (approximate)
        pixel_error = np.sqrt(final_mse) * 100  # as % of frame

    print(f"\n  ✅ Training complete")
    print(f"  Best validation loss: {best_val_loss:.6f}")
    print(f"  Approximate joint prediction error: {pixel_error:.1f}% of frame width")

    # Save training history
    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
        "pixel_error_pct": pixel_error,
        "epochs_trained": len(train_losses),
        "sequences_used": len(X),
        "input_keypoints": INPUT_KEYPOINTS,
        "target_keypoints": TARGET_KEYPOINTS,
    }
    with open(MODELS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"  Model saved: {MODELS_DIR / 'limb_predictor_best.pt'}")
    print(f"  History saved: {MODELS_DIR / 'training_history.json'}")

    return model, history


def train_numpy_fallback(X, y):
    """Simple linear regression fallback if PyTorch unavailable."""
    print("\n🧠 Training linear limb predictor (numpy fallback)")

    X_flat = X.reshape(len(X), -1)
    split = int(len(X_flat) * 0.85)
    X_train, X_val = X_flat[:split], X_flat[split:]
    y_train, y_val = y[:split], y[split:]

    # Normal equation
    A = np.hstack([X_train, np.ones((len(X_train), 1))])
    W = np.linalg.lstsq(A, y_train, rcond=None)[0]

    A_val = np.hstack([X_val, np.ones((len(X_val), 1))])
    y_pred = A_val @ W
    mse = np.mean((y_pred - y_val) ** 2)
    pixel_error = np.sqrt(mse) * 100

    np.save(MODELS_DIR / "limb_predictor_linear.npy", W)
    print(f"  Validation MSE: {mse:.6f}")
    print(f"  Approximate joint error: {pixel_error:.1f}% of frame")
    print(f"  Model saved: {MODELS_DIR / 'limb_predictor_linear.npy'}")

    return W, {"mse": float(mse), "pixel_error_pct": float(pixel_error)}


def run():
    print("\n🐕 CANINE LIMB PREDICTOR — TRAINING")
    print("=" * 60)
    print(f"Architecture: LSTM sequence model")
    print(f"Task: Given 3 legs → predict right front leg position")
    print(f"Application: Prosthetic controller seed model\n")

    X, y = load_sequences()

    if len(X) == 0:
        print("❌ No training sequences found — run kinematics first")
        return

    print(f"\nTotal sequences: {len(X)}")
    print(f"Input shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    try:
        import torch
        model, history = train_pytorch(X, y)
        print(f"\n📊 RESULTS")
        print(f"=" * 60)
        print(f"  Sequences trained on: {history['sequences_used']}")
        print(f"  Epochs: {history['epochs_trained']}")
        print(f"  Best val loss: {history['best_val_loss']:.6f}")
        print(f"  Joint prediction error: {history['pixel_error_pct']:.1f}% of frame")
        print(f"\n  This model can predict right front leg position")
        print(f"  given the other three legs — the core of the prosthetic controller.")
        print(f"\n  Next step: collect post-amputation data and fine-tune.")

    except ImportError:
        model, history = train_numpy_fallback(X, y)

    print(f"\n✅ Model ready at: {MODELS_DIR}")


if __name__ == "__main__":
    run()
