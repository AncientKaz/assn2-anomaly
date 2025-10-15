import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def detect_anomalies(data, w, q):
    num_points = len(data)
    predictions = np.zeros(num_points)

    if w > num_points:
        print("Error: Window size is larger than the dataset.")
        return predictions

    initial_window = data[0:w]
    t1 = np.percentile(initial_window, q, method="linear")
    predictions[0:w] = (initial_window >= t1).astype(int)

    for i in range(1, num_points - w + 1):
        window = data[i : i + w]
        ti = np.percentile(window, q, method="linear")
        
        new_point_index = i + w - 1
        
        if data[new_point_index] >= ti:
            predictions[new_point_index] = 1

    return predictions

def calculate_metrics(predictions, ground_truth):
    tp = np.sum((predictions == 1) & (ground_truth == 1))
    fp = np.sum((predictions == 1) & (ground_truth == 0))
    fn = np.sum((predictions == 0) & (ground_truth == 1))
    tn = np.sum((predictions == 0) & (ground_truth == 0))

    p = tp + fn
    n = tn + fp

    normal_accuracy = (tn / n) * 100 if n > 0 else 0
    anomaly_accuracy = (tp / p) * 100 if p > 0 else 0

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Normal Accuracy": normal_accuracy,
        "Anomaly Accuracy": anomaly_accuracy,
        "Total Ground Truth Anomalies": p,
    }

def plot_anomalies(df, predictions):
    plt.figure(figsize=(15, 6))
    plt.plot(df['Date'], df['NO3N'], label='Nitrate Concentration (NO3N)', color='blue', zorder=1, linewidth=0.7)

    anomaly_indices = np.where(predictions == 1)[0]
    
    plt.scatter(df['Date'].iloc[anomaly_indices], df['NO3N'].iloc[anomaly_indices], 
                color='red', label='Detected Anomaly', zorder=2, s=50)

    plt.title('Nitrate Concentration with Detected Anomalies')
    plt.xlabel('Date')
    plt.ylabel('NO3N')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig('detected_anomalies.png')
    print("\nPlot saved as detected_anomalies.png")

if __name__ == "__main__":
    try:
        df = pd.read_csv('AG_NO3_fill_cells_remove_NAN-2.csv')
        df['Date'] = pd.to_datetime(df['Date'])
    except FileNotFoundError:
        print("Error: 'AG_NO3_fill_cells_remove_NAN-2.csv' not found.")
        print("Please make sure the CSV file is in the same directory as the script.")
        exit()

    W = 1500
    Q = 99.5

    nitrate_data = df['NO3N'].values
    ground_truth_labels = df['Student_Flag'].values
    predicted_labels = detect_anomalies(nitrate_data, w=W, q=Q)

    metrics = calculate_metrics(predicted_labels, ground_truth_labels)

    print("--- Anomaly Detection Performance ---")
    print(f"Window Size (W): {W}")
    print(f"Percentile (q): {Q}")
    print("-" * 35)
    print(f"TP: {metrics['TP']} | FP: {metrics['FP']}")
    print(f"FN: {metrics['FN']} | TN: {metrics['TN']}")
    print(f"Total Ground Truth Anomalies: {metrics['Total Ground Truth Anomalies']}")
    print("-" * 35)
    print(f"Normal Event Detection Accuracy: {metrics['Normal Accuracy']:.2f}%")
    print(f"Anomaly Event Detection Accuracy: {metrics['Anomaly Accuracy']:.2f}%")
    print("-" * 35)

    plot_anomalies(df, predicted_labels)