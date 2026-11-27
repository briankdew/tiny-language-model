"""Pictures: attention heatmaps and the embedding map."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_attention_picture(weights_per_layer, text, path, title):
    """weights_per_layer: list of (heads, T, T) tensors for one example."""
    layers = len(weights_per_layer)
    heads = weights_per_layer[0].shape[0]
    chars = list(text)
    fig, axes = plt.subplots(layers, heads, figsize=(3.6 * heads, 3.4 * layers), squeeze=False)
    for l, w in enumerate(weights_per_layer):
        for h in range(heads):
            ax = axes[l][h]
            ax.imshow(w[h].numpy(), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(chars)), chars)
            ax.set_yticks(range(len(chars)), chars)
            ax.set_xlabel("looks at ...")
            ax.set_ylabel("position")
            ax.set_title(f"Layer {l + 1}, head {h + 1}", fontsize=10)
            for i in range(len(chars)):
                for j in range(i + 1):
                    v = w[h][i][j].item()
                    ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7,
                            color="white" if v > 0.5 else "black")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
