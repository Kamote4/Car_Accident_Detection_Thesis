import pandas as pd
import matplotlib.pyplot as plt
import os


def plot_comparison(df_dict):
    """Plots a comparison of performance metrics for different models."""
    metrics_to_plot = [
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]

    # Set up the plot grid
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    fig.suptitle("YOLOv8 Model Performance Comparison", fontsize=16)

    # Generate a plot for each metric
    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]
        for model_name, df in df_dict.items():
            ax.plot(
                df["epoch"], df[metric], marker="o", linestyle="-", label=model_name
            )

        ax.set_title(metric)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.legend()
        ax.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # Save the plot to a file
    plt.savefig("model_performance_comparison.png")
    print("Comparison plot saved as model_performance_comparison.png")


def find_best_epoch(df, metric="metrics/mAP50-95(B)"):
    """Finds the epoch with the best performance for a given metric."""
    best_epoch_data = df.loc[df[metric].idxmax()]
    return best_epoch_data


def main():
    """Main function to compare model results."""
    model_paths = {
        "YOLOv8n": "runs/detect/yolov8n_v3/results.csv",
        "YOLOv8s": "runs/detect/yolov8s_v3/results.csv",
        "YOLOv8m": "runs/detect/yolov8m_v3/results.csv",
    }

    epochs_to_compare = [25, 50, 75, 100]
    all_results = []
    dataframes = {}

    # Load data and extract metrics for specific epochs
    for model_name, path in model_paths.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = df.columns.str.strip()
            dataframes[model_name] = df

            for epoch in epochs_to_compare:
                epoch_data = df[df["epoch"] == epoch]
                if not epoch_data.empty:
                    epoch_metrics = {
                        "Model": model_name,
                        "Epoch": epoch,
                        "Precision": epoch_data["metrics/precision(B)"].values[0],
                        "Recall": epoch_data["metrics/recall(B)"].values[0],
                        "mAP50": epoch_data["metrics/mAP50(B)"].values[0],
                        "mAP50-95": epoch_data["metrics/mAP50-95(B)"].values[0],
                    }
                    all_results.append(epoch_metrics)
                else:
                    print(f"Warning: Data for epoch {epoch} not found for {model_name}")
        else:
            print(f"Warning: Could not find results file for {model_name} at {path}")

    if not all_results:
        print("No data to compare. Exiting.")
        return

    # Create and print a summary DataFrame
    summary_df = pd.DataFrame(all_results)
    print("--- Model Performance at Specific Epochs ---")
    print(summary_df.to_string(index=False))

    # Generate and save the comparison plot
    if dataframes:
        plot_comparison(dataframes)


if __name__ == "__main__":
    main()
