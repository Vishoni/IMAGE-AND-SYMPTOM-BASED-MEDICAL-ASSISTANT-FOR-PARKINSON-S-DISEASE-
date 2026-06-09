'''import os
import sys

# 🔹 ADD PROJECT ROOT TO PATH (FIXES src NOT FOUND)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pickle
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.utils import resample, shuffle
from src.preprocess.mri_preprocess import extract_mri_features
from src.quantum.vqc_model import QuantumBinaryClassifier

DATA_DIR = "data/archive"

X = []
y = []

print("Extracting MRI features...")

for label, cls in enumerate(["normal", "parkinson"]):
    folder = os.path.join(DATA_DIR, cls)
    for img in os.listdir(folder):
        path = os.path.join(folder, img)
        try:
            feat = extract_mri_features(path)
            X.append(feat)
            y.append(label)
        except:
            pass

X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))

# ----------------- BALANCE DATASET -----------------
X_pd = X[y == 1]
y_pd = y[y == 1]

X_norm = X[y == 0]
y_norm = y[y == 0]

X_norm_down, y_norm_down = resample(
    X_norm, y_norm,
    replace=False,
    n_samples=len(X_pd),
    random_state=42
)

X = np.vstack([X_pd, X_norm_down])
y = np.hstack([y_pd, y_norm_down])

X, y = shuffle(X, y, random_state=42)

print("Balanced samples:", len(X))

# ----------------- SCALE + PCA -----------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

pca = PCA(n_components=4)
X = pca.fit_transform(X)

os.makedirs("models", exist_ok=True)
pickle.dump((scaler, pca), open("models/scaler_pca.pkl", "wb"))

# ----------------- TRAIN QML -----------------
X_t = torch.tensor(X, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.long)

model = QuantumBinaryClassifier(4)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = torch.nn.CrossEntropyLoss()

print("Training Quantum Model...")

for epoch in range(20):
    optimizer.zero_grad()
    out = model(X_t)
    loss = loss_fn(out, y_t)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1} Loss:", loss.item())

torch.save(model.state_dict(), "models/quantum_parkinson_model.pt")
print("Model saved successfully.")''' 

import os
import sys
sys.path.append(os.path.abspath("."))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.metrics import accuracy_score, classification_report

from src.preprocess.mri_preprocess import extract_mri_features
from src.quantum.vqc_model import QuantumBinaryClassifier



DATA_PATH = "data/archive"
MODEL_PATH = "models/quantum_parkinson_model.pt"
PCA_PATH = "models/scaler_pca.pkl"

EPOCHS = 120
LEARNING_RATE = 0.003
BATCH_SIZE = 32
N_QUBITS = 4



print("Loading MRI dataset...")

X = []
y = []

for label, cls in enumerate(["normal", "parkinson"]):
    folder = os.path.join(DATA_PATH, cls)

    for img in os.listdir(folder):
        img_path = os.path.join(folder, img)

        try:
            features = extract_mri_features(img_path)
            X.append(features)
            y.append(label)
        except:
            continue

X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))



print("Balancing dataset...")

X_normal = X[y == 0]
X_parkinson = X[y == 1]

min_samples = min(len(X_normal), len(X_parkinson))

X_normal_bal = resample(X_normal,
                        replace=False,
                        n_samples=min_samples,
                        random_state=42)

X_parkinson_bal = resample(X_parkinson,
                           replace=False,
                           n_samples=min_samples,
                           random_state=42)

X_balanced = np.vstack((X_normal_bal, X_parkinson_bal))
y_balanced = np.array([0]*min_samples + [1]*min_samples)

print("Balanced samples per class:", min_samples)


print("Applying scaling and PCA...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_balanced)

pca = PCA(n_components=N_QUBITS)
X_reduced = pca.fit_transform(X_scaled)

pickle.dump((scaler, pca), open(PCA_PATH, "wb"))



X_train, X_test, y_train, y_test = train_test_split(
    X_reduced,
    y_balanced,
    test_size=0.2,
    random_state=42,
    stratify=y_balanced
)


X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)



print("Initializing Quantum Model...")

model = QuantumBinaryClassifier(N_QUBITS)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

best_accuracy = 0



print("Training started...\n")

for epoch in range(EPOCHS):

    model.train()

    permutation = torch.randperm(X_train.size()[0])

    for i in range(0, X_train.size()[0], BATCH_SIZE):

        indices = permutation[i:i+BATCH_SIZE]
        batch_x = X_train[indices]
        batch_y = y_train[indices]

        optimizer.zero_grad()

        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()

  
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test)
        _, preds = torch.max(test_outputs, 1)
        acc = accuracy_score(y_test.numpy(), preds.numpy())

    if acc > best_accuracy:
        best_accuracy = acc
        torch.save(model.state_dict(), MODEL_PATH)

    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | Test Accuracy: {acc:.4f}")


print("\nTraining Complete.")
print("Best Test Accuracy:", best_accuracy)



model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

with torch.no_grad():
    test_outputs = model(X_test)
    _, preds = torch.max(test_outputs, 1)

print("\nClassification Report:")
print(classification_report(y_test.numpy(), preds.numpy()))
