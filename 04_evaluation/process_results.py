import re
import csv
import argparse


def calculate_f1(precision, recall):
    """Calculates the F1 score."""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def process_yolov7(input_file, output_file):
    """Processes the results.txt file from YOLOv7."""
    best_precision = (0, 0)
    best_recall = (0, 0)
    best_map_50 = (0, 0)
    best_map_50_95 = (0, 0)
    best_f1_score = (0, 0)

    with open(input_file, "r") as f_in, open(output_file, "w") as f_out:
        f_out.write("Epoch\tPrecision\tRecall\tmAP@.5\tmAP@.5:.95\tF1-Score\n")
        f_out.write("-----\t---------\t------\t------\t----------\t--------\n")
        for line in f_in:
            columns = re.split(r"\s+", line.strip())
            if len(columns) >= 12:
                try:
                    epoch = int(columns[0].split("/")[0])
                    precision = float(columns[8])
                    recall = float(columns[9])
                    map_50 = float(columns[10])
                    map_50_95 = float(columns[11])
                    f1_score = calculate_f1(precision, recall)

                    if precision > best_precision[0]:
                        best_precision = (precision, epoch)
                    if recall > best_recall[0]:
                        best_recall = (recall, epoch)
                    if map_50 > best_map_50[0]:
                        best_map_50 = (map_50, epoch)
                    if map_50_95 > best_map_50_95[0]:
                        best_map_50_95 = (map_50_95, epoch)
                    if f1_score > best_f1_score[0]:
                        best_f1_score = (f1_score, epoch)

                    f_out.write(
                        f"{epoch}\t{precision:.4f}\t\t{recall:.4f}\t{map_50:.4f}\t{map_50_95:.4f}\t\t{f1_score:.4f}\n"
                    )
                except (ValueError, IndexError):
                    continue

        f_out.write("\n-----------------------------\n")
        f_out.write("BEST METRICS ACHIEVED\n")
        f_out.write("-----------------------------\n")
        f_out.write(
            f"Best Precision: {best_precision[0]:.4f} (Epoch {best_precision[1]})\n"
        )
        f_out.write(f"Best Recall:    {best_recall[0]:.4f} (Epoch {best_recall[1]})\n")
        f_out.write(f"Best mAP@.5:    {best_map_50[0]:.4f} (Epoch {best_map_50[1]})\n")
        f_out.write(
            f"Best mAP@.5:.95:{best_map_50_95[0]:.4f} (Epoch {best_map_50_95[1]})\n"
        )
        f_out.write(
            f"Best F1-Score:  {best_f1_score[0]:.4f} (Epoch {best_f1_score[1]})\n"
        )

    print(f"Processed YOLOv7 results and saved to {output_file}")


def process_yolov8(input_file, output_file):
    """Processes the results.csv file from YOLOv8."""
    best_precision = (0, 0)
    best_recall = (0, 0)
    best_map_50 = (0, 0)
    best_map_50_95 = (0, 0)
    best_f1_score = (0, 0)

    with open(input_file, "r") as f_in, open(output_file, "w") as f_out:
        f_out.write("Epoch\tPrecision\tRecall\tmAP@.5\tmAP@.5:.95\tF1-Score\n")
        f_out.write("-----\t---------\t------\t------\t----------\t--------\n")
        reader = csv.DictReader(f_in)
        # Strip any whitespace from header names
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            try:
                epoch = int(row["epoch"]) - 1  # Epochs are 1-based in CSV
                precision = float(row["metrics/precision(B)"])
                recall = float(row["metrics/recall(B)"])
                map_50 = float(row["metrics/mAP50(B)"])
                map_50_95 = float(row["metrics/mAP50-95(B)"])
                f1_score = calculate_f1(precision, recall)

                if precision > best_precision[0]:
                    best_precision = (precision, epoch)
                if recall > best_recall[0]:
                    best_recall = (recall, epoch)
                if map_50 > best_map_50[0]:
                    best_map_50 = (map_50, epoch)
                if map_50_95 > best_map_50_95[0]:
                    best_map_50_95 = (map_50_95, epoch)
                if f1_score > best_f1_score[0]:
                    best_f1_score = (f1_score, epoch)

                f_out.write(
                    f"{epoch}\t{precision:.4f}\t\t{recall:.4f}\t{map_50:.4f}\t{map_50_95:.4f}\t\t{f1_score:.4f}\n"
                )
            except (ValueError, KeyError) as e:
                print(f"Skipping row due to error: {e}")
                continue

        f_out.write("\n-----------------------------\n")
        f_out.write("BEST METRICS ACHIEVED\n")
        f_out.write("-----------------------------\n")
        f_out.write(
            f"Best Precision: {best_precision[0]:.4f} (Epoch {best_precision[1]})\n"
        )
        f_out.write(f"Best Recall:    {best_recall[0]:.4f} (Epoch {best_recall[1]})\n")
        f_out.write(f"Best mAP@.5:    {best_map_50[0]:.4f} (Epoch {best_map_50[1]})\n")
        f_out.write(
            f"Best mAP@.5:.95:{best_map_50_95[0]:.4f} (Epoch {best_map_50_95[1]})\n"
        )
        f_out.write(
            f"Best F1-Score:  {best_f1_score[0]:.4f} (Epoch {best_f1_score[1]})\n"
        )

    print(f"Processed YOLOv8 results and saved to {output_file}")


def main():
    # YOLOv7
    # process_yolov7("yolov7-custom15/results.txt", "yolov7-custom15_P_R_mAP_F1.txt")

    # YOLOv8n
    # process_yolov8("yolov8n_binary3/results.csv", "yolov8n_binary3_P_R_mAP_F1.txt")

    # YOLOv8m
    # process_yolov8("yolov8m_v3/results.csv", "yolov8m_v3_P_R_mAP_F1.txt")

    # Process YOLOv8 variants
    process_yolov8("Yolov8_n_s_m/yolov8n_v3/results.csv", "yolov8n_v3_P_R_mAP_F1.txt")
    process_yolov8("Yolov8_n_s_m/yolov8s_v3/results.csv", "yolov8s_v3_P_R_mAP_F1.txt")
    process_yolov8("Yolov8_n_s_m/yolov8m_v3/results.csv", "yolov8m_v3_P_R_mAP_F1.txt")


if __name__ == "__main__":
    main()
