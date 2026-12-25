"""Lab 2: a neural network from scratch (NumPy only for the network).
Run:  python lab2.py
"""
import os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# N(0, 0.01) is read as mean 0, VARIANCE 0.01, so the standard deviation is 0.1
INIT_STD = 0.1

# ---------- Task 1: data ----------
def load_data():
    d = load_digits()
    X = d.data / 16.0                      # pixels 0..16 -> 0..1
    Y = np.eye(10)[d.target]               # one-hot: 3 -> [0,0,0,1,0,...]
    return train_test_split(X, Y, test_size=0.3, stratify=d.target, random_state=42)

# ---------- Task 2: parameters ----------
def init_params(W, rng):
    sizes = [64, W, W, 10]
    p = {}
    for i in range(3):
        p[f"W{i+1}"] = rng.normal(0, INIT_STD, (sizes[i], sizes[i+1]))
        p[f"b{i+1}"] = np.zeros(sizes[i+1])
    return p

# ---------- Task 3: forward pass ----------
def relu(z):
    return np.maximum(0, z)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)   # avoids overflow, same result
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def forward(X, p):
    z1 = X  @ p["W1"] + p["b1"];  a1 = relu(z1)     # (batch, W)
    z2 = a1 @ p["W2"] + p["b2"];  a2 = relu(z2)     # (batch, W)
    z3 = a2 @ p["W3"] + p["b3"];  P  = softmax(z3)  # (batch, 10)
    return P, (X, z1, a1, z2, a2)          # saved for backprop

# ---------- Task 4: loss ----------
def cross_entropy(P, Y):
    # mean over the batch of -log(probability given to the correct class)
    return -np.mean(np.sum(Y * np.log(P + 1e-12), axis=1))

# ---------- Task 5: backward pass (chain rule, last layer first) ----------
def backward(P, Y, cache, p):
    X, z1, a1, z2, a2 = cache
    g = {}
    d3 = (P - Y) / len(Y)                  # dL/dz3 (softmax + cross-entropy)
    g["W3"] = a2.T @ d3;  g["b3"] = d3.sum(axis=0)
    d2 = (d3 @ p["W3"].T) * (z2 > 0)       # dL/dz2; ReLU slope is 1 or 0
    g["W2"] = a1.T @ d2;  g["b2"] = d2.sum(axis=0)
    d1 = (d2 @ p["W2"].T) * (z1 > 0)       # dL/dz1
    g["W1"] = X.T @ d1;   g["b1"] = d1.sum(axis=0)
    return g

def gradient_check(X, Y, W, eps=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    p = init_params(W, rng)
    P, cache = forward(X, p)
    g = backward(P, Y, cache, p)
    passed = 0
    print(f"\nGradient check, W={W}")
    for k in range(10):
        name = f"W{rng.integers(1, 4)}"
        # skip weights with zero gradient (e.g. always-black pixels): 0 vs 0 tests nothing
        nz = np.argwhere(np.abs(g[name]) > 1e-4)
        i, j = nz[rng.integers(len(nz))]
        old = p[name][i, j]
        p[name][i, j] = old + eps;  plus  = cross_entropy(forward(X, p)[0], Y)
        p[name][i, j] = old - eps;  minus = cross_entropy(forward(X, p)[0], Y)
        p[name][i, j] = old
        num, ana = (plus - minus) / (2 * eps), g[name][i, j]
        err = abs(num - ana) / (abs(num) + abs(ana))
        passed += err < 1e-6
        print(f"  {name}[{i:2d},{j:2d}] analytic={ana: .6e} numeric={num: .6e} rel.err={err:.1e}")
    print(f"  passed {passed}/10")
    return passed

# ---------- Task 6: training ----------
def accuracy(X, Y, p):
    return np.mean(forward(X, p)[0].argmax(1) == Y.argmax(1))

def train(Xtr, Ytr, W, lr, epochs=50, batch=32, seed=42):
    rng = np.random.default_rng(seed)
    p = init_params(W, rng)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(Xtr))             # shuffle
        for s in range(0, len(Xtr), batch):
            idx = order[s:s+batch]
            P, cache = forward(Xtr[idx], p)
            g = backward(P, Ytr[idx], cache, p)
            for k in p:
                p[k] -= lr * g[k]                     # gradient descent step
        history.append(cross_entropy(forward(Xtr, p)[0], Ytr))
        print(f"  W={W} lr={lr} epoch {epoch+1:2d} loss={history[-1]:.4f} "
              f"train_acc={accuracy(Xtr, Ytr, p):.3f}")
    return p, history

# ---------- Task 7: timing ----------
def timing(X, Y, W, runs=100):
    p = init_params(W, np.random.default_rng(0))
    tf, tb = [], []
    for _ in range(runs):
        t0 = time.perf_counter(); P, cache = forward(X, p)
        t1 = time.perf_counter(); backward(P, Y, cache, p)
        t2 = time.perf_counter()
        tf.append(t1 - t0); tb.append(t2 - t1)
    f, b = np.median(tf) * 1e6, np.median(tb) * 1e6
    print(f"  W={W} batch={len(X)}: forward {f:.1f} us, backward {b:.1f} us, ratio {b/f:.2f}")

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    Xtr, Xte, Ytr, Yte = load_data()
    print("train", Xtr.shape, "test", Xte.shape)

    for W in (16, 64):
        P, _ = forward(Xtr[:32], init_params(W, np.random.default_rng(42)))
        assert P.shape == (32, 10) and np.allclose(P.sum(1), 1, atol=1e-6, rtol=0)
        print(f"W={W}: shape OK, rows sum to 1, initial loss {cross_entropy(P, Ytr[:32]):.4f}")

    for W in (16, 64):
        assert gradient_check(Xtr[:32], Ytr[:32], W) >= 9, "gradient check failed"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    summary = []
    for ax, W in zip(axes, (16, 64)):
        for lr in (0.001, 0.01, 0.1):
            p, h = train(Xtr, Ytr, W, lr)
            summary.append((W, lr, h[-1], accuracy(Xte, Yte, p)))
            ax.plot(range(1, 51), h, label=f"lr={lr}")
        ax.set(title=f"Hidden width W={W}", xlabel="epoch", ylabel="training loss")
        ax.legend()
    plt.tight_layout()
    plt.savefig("results/loss_curves.png", dpi=150)

    print("\nFinal results")
    for W, lr, loss, acc in summary:
        print(f"  W={W:2d} lr={lr:<5} train_loss={loss:.4f} test_acc={acc:.4f}")

    print("\nTiming (median of 100 runs)")
    for W in (16, 64):
        timing(Xtr[:32], Ytr[:32], W)
