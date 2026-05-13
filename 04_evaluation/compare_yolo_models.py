import os
import pandas as pd
import glob


def calculate_f1_score(precision, recall):
    """Calculates the F1 score."""
    return (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )


def get_model_performance(base_path="runs/detect"):
    """
    Reads the last epoch results from results.csv for each YOLOv8 model variant.
    """
    model_dirs = glob.glob(os.path.join(base_path, "yolov8*_v3"))

    results = []

    for model_dir in model_dirs:
        results_file = os.path.join(model_dir, "results.csv")
        if os.path.exists(results_file):
            try:
                df = pd.read_csv(results_file)
                # Clean up column names by stripping whitespace
                df.columns = df.columns.str.strip()

                last_epoch = df.iloc[-1]

                model_name = os.path.basename(model_dir).replace("_v3", "")

                precision = last_epoch["metrics/precision(B)"]
                recall = last_epoch["metrics/recall(B)"]
                map50 = last_epoch["metrics/mAP50(B)"]
                map50_95 = last_epoch["metrics/mAP50-95(B)"]
                f1_score = calculate_f1_score(precision, recall)

                results.append(
                    {
                        "Model": model_name,
                        "Precision": precision,
                        "Recall": recall,
                        "mAP50": map50,
                        "mAP50-95": map50_95,
                        "F1-Score": f1_score,
                    }
                )
            except Exception as e:
                print(f"Could not process {results_file}: {e}")

    return pd.DataFrame(results)


def main():
    """
    Main function to generate the model performance comparison table.
    """
    performance_df = get_model_performance()

    if performance_df.empty:
        print("No model results found.")
        return

    # Sort by model name to have a consistent order (n, s, m)
    performance_df["sort_order"] = performance_df["Model"].apply(
        lambda x: {"yolov8n": 0, "yolov8s": 1, "yolov8m": 2}.get(x, 99)
    )
    performance_df = performance_df.sort_values(by="sort_order").drop(
        columns=["sort_order"]
    )

    # Format the output string
    header = f"{'Model':<10}| {'Precision':<12}| {'Recall':<10}| {'mAP50':<10}| {'mAP50-95':<10}| {'F1-Score':<10}\n"
    separator = "-" * (len(header) - 1) + "\n"

    body = ""
    for _, row in performance_df.iterrows():
        body += f"{row['Model']:<10}| {row['Precision']:<12.4f}| {row['Recall']:<10.4f}| {row['mAP50']:<10.4f}| {row['mAP50-95']:<10.4f}| {row['F1-Score']:<10.4f}\n"

    output_string = header + separator + body

    # Write to a text file
    output_filename = "model_performance_comparison.txt"
    with open(output_filename, "w") as f:
        f.write(output_string)

    print(
        f"Model performance comparison table has been generated in '{output_filename}'"
    )
    print("\n" + output_string)


if __name__ == "__main__":
    main()
