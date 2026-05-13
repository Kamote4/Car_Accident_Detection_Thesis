import re


def calculate_f1(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def main():
    input_file = "yolov7-custom15/results.txt"
    output_file = "yolov7_results_F1_score.txt"

    with open(input_file, "r") as f_in, open(output_file, "w") as f_out:
        f_out.write("Epoch\tF1-Score\n")
        f_out.write("-----\t--------\n")

        for line in f_in:
            # Use regex to handle variable whitespace
            columns = re.split(r"\s+", line.strip())

            if len(columns) >= 10:
                try:
                    epoch_str = columns[0]
                    # Extract epoch number before the '/'
                    epoch = int(epoch_str.split("/")[0])

                    precision = float(columns[8])
                    recall = float(columns[9])

                    f1_score = calculate_f1(precision, recall)

                    f_out.write(f"{epoch}\t{f1_score:.4f}\n")
                except (ValueError, IndexError):
                    # Skip lines that don't have the expected format
                    continue

    print(f"F1 scores calculated and saved to {output_file}")


if __name__ == "__main__":
    main()
