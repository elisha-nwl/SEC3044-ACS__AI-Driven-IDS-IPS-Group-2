import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = r"D:\Advanced Topics in Computer Security\Assignment"

def find_file(filename, search_root):
    for root, _, files in os.walk(search_root):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(f"Could not find {filename} anywhere inside {search_root}")

df_cic = pd.read_csv(find_file("CICIDS2017_output_models.csv", BASE_DIR))
df_unsw = pd.read_csv(find_file("UNSW_output_models.csv", BASE_DIR))

sns.set_theme(style="whitegrid", font_scale=1.0)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

for ax, (ds_name, df_sub, y_min) in zip(
    axes,
    [("CIC-IDS2017", df_cic, 0.88), ("UNSW-NB15", df_unsw, 0.55)]
):
    melted = df_sub.melt(id_vars=["model"], value_vars=metrics, var_name="Metric", value_name="Score")
    melted["Metric"] = melted["Metric"].map(dict(zip(metrics, labels)))
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", ax=ax)
    ax.set_title(f"{ds_name} Model Comparison")
    ax.set_ylim(y_min, 1.01)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=15)
    if ax == axes[0]:
        ax.get_legend().remove()
    else:
        ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
plt.savefig("Figure_4_model_comparison.png", dpi=300)
plt.close()
print("Saved Figure_4_model_comparison.png in Member 5!")