"""Pictures: attention heatmaps and the embedding map."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_attention_picture(weights_per_layer, text, path, title):
    """weights_per_layer: list of (heads, T, T) tensors for one example."""
    layers = len(weights_per_layer)
    heads = weights_per_layer[0].shape[0]
    chars = list(text)
    size = 3.6 if len(chars) <= 12 else 5.5
    fig, axes = plt.subplots(layers, heads, figsize=(size * heads, size * 0.95 * layers), squeeze=False)
    for l, w in enumerate(weights_per_layer):
        for h in range(heads):
            ax = axes[l][h]
            ax.imshow(w[h].numpy(), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(chars)), chars)
            ax.set_yticks(range(len(chars)), chars)
            ax.set_xlabel("looks at ...")
            ax.set_ylabel("position")
            ax.set_title(f"Layer {l + 1}, head {h + 1}", fontsize=10)
            if len(chars) > 12:
                continue
            for i in range(len(chars)):
                for j in range(i + 1):
                    v = w[h][i][j].item()
                    ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7,
                            color="white" if v > 0.5 else "black")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_loss_picture(history, path):
    steps = [h["step"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, [h["train_loss"] for h in history], label="Training work", color="#2a6fdb")
    ax.plot(steps, [h["held_out_loss"] for h in history], label="Hidden problems' work (never trained on)", color="#e07b00")
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss (lower = better guesses, log scale)")
    ax.set_title("How wrong the model's next-character guesses are, over training")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_embedding_picture(before, after, labels, path):
    """before/after: (n_symbols, dim) tensors. Draws each squashed to 2-D."""
    import torch
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, w, title in [(axes[0], before, "BEFORE training (random)"), (axes[1], after, "AFTER training")]:
        w = w - w.mean(0)
        _, _, v = torch.pca_lowrank(w, q=2, center=False)
        xy = (w @ v[:, :2]).numpy()
        for (x, y), lab in zip(xy, labels):
            digit = lab.isdigit()
            ax.scatter(x, y, s=260, color="#2a6fdb" if digit else "#e07b00", alpha=0.25)
            ax.text(x, y, lab, ha="center", va="center", fontsize=13, weight="bold")
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Map of the symbols' embeddings (closer = treated as more similar)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
