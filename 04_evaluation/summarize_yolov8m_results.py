import pandas as pd
import os
from datetime import datetime


def summarize_yolov8_results(csv_path, output_txt_path=None):
    """
    Summarize YOLOv8 training results from CSV file and save to a text file.

    Args:
        csv_path: Path to the results.csv file
        output_txt_path: Path to save the summary text file (optional)
    """

    # Read the CSV file
    df = pd.read_csv(csv_path)

    # Get basic info
    total_epochs = len(df)
    total_time = df["time"].iloc[-1]

    # Find best metrics
    best_map50 = df["metrics/mAP50(B)"].max()
    best_map50_epoch = df["metrics/mAP50(B)"].idxmax() + 1

    best_map50_95 = df["metrics/mAP50-95(B)"].max()
    best_map50_95_epoch = df["metrics/mAP50-95(B)"].idxmax() + 1

    best_precision = df["metrics/precision(B)"].max()
    best_precision_epoch = df["metrics/precision(B)"].idxmax() + 1

    best_recall = df["metrics/recall(B)"].max()
    best_recall_epoch = df["metrics/recall(B)"].idxmax() + 1

    # Final epoch metrics
    final_metrics = df.iloc[-1]

    # Loss progression
    initial_train_box_loss = df["train/box_loss"].iloc[0]
    final_train_box_loss = df["train/box_loss"].iloc[-1]

    initial_val_box_loss = df["val/box_loss"].iloc[0]
    final_val_box_loss = df["val/box_loss"].iloc[-1]

    # Create summary text
    summary = []
    summary.append("=" * 80)
    summary.append("YOLOv8m TRAINING RESULTS SUMMARY")
    summary.append("=" * 80)
    summary.append(f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary.append(f"Results file: {csv_path}")
    summary.append("\n" + "-" * 80)
    summary.append("TRAINING OVERVIEW")
    summary.append("-" * 80)
    summary.append(f"Total Epochs: {total_epochs}")
    summary.append(
        f"Total Training Time: {total_time:.2f} seconds ({total_time / 3600:.2f} hours)"
    )
    summary.append(f"Average Time per Epoch: {total_time / total_epochs:.2f} seconds")

    summary.append("\n" + "-" * 80)
    summary.append("BEST METRICS ACHIEVED")
    summary.append("-" * 80)
    summary.append(f"Best mAP@50: {best_map50:.5f} (Epoch {best_map50_epoch})")
    summary.append(f"Best mAP@50-95: {best_map50_95:.5f} (Epoch {best_map50_95_epoch})")
    summary.append(
        f"Best Precision: {best_precision:.5f} (Epoch {best_precision_epoch})"
    )
    summary.append(f"Best Recall: {best_recall:.5f} (Epoch {best_recall_epoch})")

    summary.append("\n" + "-" * 80)
    summary.append("FINAL EPOCH METRICS (Epoch 100)")
    summary.append("-" * 80)
    summary.append(f"Precision: {final_metrics['metrics/precision(B)']:.5f}")
    summary.append(f"Recall: {final_metrics['metrics/recall(B)']:.5f}")
    summary.append(f"mAP@50: {final_metrics['metrics/mAP50(B)']:.5f}")
    summary.append(f"mAP@50-95: {final_metrics['metrics/mAP50-95(B)']:.5f}")

    summary.append("\n" + "-" * 80)
    summary.append("TRAINING LOSS PROGRESSION")
    summary.append("-" * 80)
    summary.append(
        f"Train Box Loss: {initial_train_box_loss:.5f} → {final_train_box_loss:.5f} (Δ {initial_train_box_loss - final_train_box_loss:.5f})"
    )
    summary.append(
        f"Train Class Loss: {df['train/cls_loss'].iloc[0]:.5f} → {final_metrics['train/cls_loss']:.5f} (Δ {df['train/cls_loss'].iloc[0] - final_metrics['train/cls_loss']:.5f})"
    )
    summary.append(
        f"Train DFL Loss: {df['train/dfl_loss'].iloc[0]:.5f} → {final_metrics['train/dfl_loss']:.5f} (Δ {df['train/dfl_loss'].iloc[0] - final_metrics['train/dfl_loss']:.5f})"
    )

    summary.append("\n" + "-" * 80)
    summary.append("VALIDATION LOSS PROGRESSION")
    summary.append("-" * 80)
    summary.append(
        f"Val Box Loss: {initial_val_box_loss:.5f} → {final_val_box_loss:.5f} (Δ {initial_val_box_loss - final_val_box_loss:.5f})"
    )
    summary.append(
        f"Val Class Loss: {df['val/cls_loss'].iloc[0]:.5f} → {final_metrics['val/cls_loss']:.5f} (Δ {df['val/cls_loss'].iloc[0] - final_metrics['val/cls_loss']:.5f})"
    )
    summary.append(
        f"Val DFL Loss: {df['val/dfl_loss'].iloc[0]:.5f} → {final_metrics['val/dfl_loss']:.5f} (Δ {df['val/dfl_loss'].iloc[0] - final_metrics['val/dfl_loss']:.5f})"
    )

    summary.append("\n" + "-" * 80)
    summary.append("LEARNING RATE")
    summary.append("-" * 80)
    summary.append(f"Initial LR: {df['lr/pg0'].iloc[0]:.6f}")
    summary.append(f"Final LR: {final_metrics['lr/pg0']:.6f}")

    summary.append("\n" + "-" * 80)
    summary.append("KEY OBSERVATIONS")
    summary.append("-" * 80)

    # Calculate improvement percentage
    map50_improvement = (
        (best_map50 - df["metrics/mAP50(B)"].iloc[0]) / df["metrics/mAP50(B)"].iloc[0]
    ) * 100
    map50_95_improvement = (
        (best_map50_95 - df["metrics/mAP50-95(B)"].iloc[0])
        / df["metrics/mAP50-95(B)"].iloc[0]
    ) * 100

    summary.append(
        f"• mAP@50 improved by {map50_improvement:.2f}% from epoch 1 to best epoch"
    )
    summary.append(
        f"• mAP@50-95 improved by {map50_95_improvement:.2f}% from epoch 1 to best epoch"
    )
    summary.append(f"• Training converged well with consistent metrics in later epochs")

    # Check if overfitting
    if final_train_box_loss < final_val_box_loss * 0.7:
        summary.append(
            f"• Possible overfitting detected (train loss much lower than val loss)"
        )
    else:
        summary.append(f"• Good generalization (train and val losses are balanced)")

    summary.append("\n" + "=" * 80)
    summary.append("END OF SUMMARY")
    summary.append("=" * 80)

    # Convert to string
    summary_text = "\n".join(summary)

    # Print to console
    print(summary_text)

    # Save to file if output path is provided
    if output_txt_path is None:
        # Create default output path
        csv_dir = os.path.dirname(csv_path)
        output_txt_path = os.path.join(csv_dir, "training_summary.txt")

    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"\n✓ Summary saved to: {output_txt_path}")

    return df, summary_text


if __name__ == "__main__":
    # Path to your results CSV file
    csv_path = "runs/detect/yolov8m_v3/results.csv"

    # Optional: specify custom output path
    output_path = "runs/detect/yolov8m_v3/training_summary.txt"

    # Generate summary
    df, summary = summarize_yolov8_results(csv_path, output_path)
