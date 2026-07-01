"""
evaluate_model.py

Avalia as previsões do detect.py contra os timeframes de referência.

Avaliação por período (alinhada com o paper): se >= 1 segundo de vespa detetado num período → previsto=1.
Avaliação por segundo (apenas para vídeos de uma só classe): cada segundo é uma amostra independente.

Comportamento por defeito (sem argumentos): avaliação global de todas as gravações completas.
Com --predictions e --periods: avalia uma gravação ou segmento específico.

Usage:
    python evaluate_model.py
    python evaluate_model.py --predictions predictions_29-06-23.csv --periods timeframes_29-06.csv

Arguments:
    --predictions   Ficheiro CSV de previsões em results/ (gerado por detect.py --export)
    --periods       Ficheiro CSV de timeframes em data_timeframes/
"""

import os
import csv
import glob
import argparse

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(SRC_DIR)
RESULTS = os.path.join(MODULE_DIR, "results")
TIMEFRAMES_DIR = os.path.join(MODULE_DIR, "data_timeframes")
os.makedirs(RESULTS, exist_ok=True)

MIN_HORNET_SECONDS = 1
NOT_AVAILABLE = "NA"


# Lê o CSV de previsões gerado por detect.py --export.
def load_predictions(file_path):
    time_s_list = []
    df1_list = []
    df2_list = []
    predicted_class_list = []
    hornet_detected_list = []

    with open(file_path, "r", encoding="utf-8") as file_obj:
        reader = csv.DictReader(file_obj)
        for row in reader:
            time_s_list.append(float(row["time_s"]))
            df1_list.append(float(row["df1"]))
            df2_list.append(float(row["df2"]))
            predicted_class_list.append(row["predicted_class"])
            hornet_detected_list.append(int(row["hornet_detected"]))

    predictions = {
        "time_s": time_s_list,
        "df1": df1_list,
        "df2": df2_list,
        "predicted_class": predicted_class_list,
        "hornet_detected": hornet_detected_list,
    }
    return predictions


# Lê o CSV de timeframes de referência.
def load_periods(file_path):
    periods = []

    with open(file_path, "r", encoding="utf-8") as file_obj:
        reader = csv.DictReader(file_obj)
        for row in reader:
            period = {
                "start": float(row["start"]),
                "end": float(row["end"]),
                "ground_truth": int(row["present"]),
                "label": row["label"],
            }
            periods.append(period)
    # print(periods)
    return periods


# Conta os valores da matriz de confusão a partir de listas de rótulos reais e previstos.
def count_confusion_values(real_labels, predicted_labels):
    # TP = true positive, detect hornet when there is one
    # TN = true negative, not detect hornet when there is none
    # FP = false positive, detect hornet when there is none
    # FN = false negative, not detect hornet when there is one
    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for i in range(len(real_labels)):
        real = real_labels[i]
        pred = predicted_labels[i]

        if real == 1 and pred == 1:
            tp += 1
        elif real == 0 and pred == 0:
            tn += 1
        elif real == 0 and pred == 1:
            fp += 1
        elif real == 1 and pred == 0:
            fn += 1

    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


# Calcula as métricas derivadas a partir dos valores da matriz de confusão.
def compute_metrics(tp, tn, fp, fn):
    n_total = tp + tn + fp + fn

    if n_total > 0:
        accuracy = (tp + tn) / n_total
    else:
        accuracy = NOT_AVAILABLE

    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = NOT_AVAILABLE

    if tp + fn > 0:
        recall = tp / (tp + fn)
    else:
        recall = NOT_AVAILABLE

    if tn + fp > 0:
        specificity = tn / (tn + fp)
    else:
        specificity = NOT_AVAILABLE

    if precision == NOT_AVAILABLE or recall == NOT_AVAILABLE:
        f1 = NOT_AVAILABLE
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    metrics = {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "n_total": n_total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }
    return metrics


# Formata um valor numérico com 4 casas decimais, ou devolve "NA".
def format_metric(value):
    if value == NOT_AVAILABLE:
        return NOT_AVAILABLE
    return f"{value:.4f}"


# Verifica se todos os períodos pertencem à mesma classe (todos positivos ou todos negativos).
def is_single_class(periods):
    first_ground_truth = periods[0]["ground_truth"]
    for period in periods:
        if period["ground_truth"] != first_ground_truth:
            return False
    return True


# Avaliação por período: se >= MIN_HORNET_SECONDS segundos com vespa → período previsto como positivo.
def evaluate_by_period(predictions, periods):
    period_details = []
    real_labels = []
    predicted_labels = []

    for period in periods:
        start = period["start"]
        end = period["end"]
        ground_truth = period["ground_truth"]
        label = period["label"]

        # Conta quantos segundos deste período têm vespa detetada.
        seconds_analyzed = 0
        hornet_seconds = 0
        for i in range(len(predictions["time_s"])):
            time_s = predictions["time_s"][i]
            if start <= time_s < end:
                seconds_analyzed += 1
                if predictions["hornet_detected"][i] == 1:
                    hornet_seconds += 1

        if hornet_seconds >= MIN_HORNET_SECONDS:
            prediction = 1
        else:
            prediction = 0

        if prediction == ground_truth:
            is_correct = 1
        else:
            is_correct = 0

        detail = {
            "label": label,
            "start": start,
            "end": end,
            "duration_s": end - start,
            "seconds_analyzed": seconds_analyzed,
            "hornet_seconds": hornet_seconds,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "is_correct": is_correct,
        }
        period_details.append(detail)
        real_labels.append(ground_truth)
        predicted_labels.append(prediction)

    return period_details, real_labels, predicted_labels


# Avaliação por segundo: só para vídeos de uma única classe (todos positivos ou todos negativos).
def evaluate_by_second(predictions, periods):
    real_labels = []
    predicted_labels = []

    for i in range(len(predictions["time_s"])):
        time_s = predictions["time_s"][i]
        hornet_detected = predictions["hornet_detected"][i]

        # Encontra o período a que este segundo pertence.
        ground_truth = None
        for period in periods:
            if period["start"] <= time_s < period["end"]:
                ground_truth = period["ground_truth"]
                break

        # Segundos fora de todos os períodos são ignorados.
        if ground_truth is None:
            continue

        real_labels.append(ground_truth)
        predicted_labels.append(hornet_detected)

    return real_labels, predicted_labels


# Imprime um bloco de métricas com TP/TN/FP/FN e as métricas derivadas.
def print_metrics_block(label, metrics):
    tp = metrics["TP"]
    tn = metrics["TN"]
    fp = metrics["FP"]
    fn = metrics["FN"]

    print(f"{label}:")
    print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"  accuracy    : {format_metric(metrics['accuracy'])}")
    print(f"  precision   : {format_metric(metrics['precision'])}")
    print(f"  recall      : {format_metric(metrics['recall'])}")
    print(f"  specificity : {format_metric(metrics['specificity'])}")
    print(f"  f1          : {format_metric(metrics['f1'])}")


# Grava os resultados num CSV com secções de detalhe por período, métricas de período e opcionalmente por segundo.
def save_results_csv(name, period_details, period_metrics, second_metrics=None):
    file_path = os.path.join(RESULTS, f"eval_{name}.csv")

    with open(file_path, "w", newline="", encoding="utf-8") as file_obj:
        writer = csv.writer(file_obj)

        if period_details is not None:
            writer.writerow(["PERIOD DETAIL"])
            writer.writerow([
                "label", "start", "end", "duration_s",
                "seconds_analyzed", "hornet_seconds",
                "ground_truth", "prediction", "is_correct",
            ])
            for detail in period_details:
                writer.writerow([
                    detail["label"],
                    detail["start"],
                    detail["end"],
                    detail["duration_s"],
                    detail["seconds_analyzed"],
                    detail["hornet_seconds"],
                    detail["ground_truth"],
                    detail["prediction"],
                    detail["is_correct"],
                ])
            writer.writerow([])

        writer.writerow(["PERIOD EVALUATE"])
        writer.writerow(["metric", "value"])
        writer.writerow(["TP", period_metrics["TP"]])
        writer.writerow(["TN", period_metrics["TN"]])
        writer.writerow(["FP", period_metrics["FP"]])
        writer.writerow(["FN", period_metrics["FN"]])
        writer.writerow(["n_total", period_metrics["n_total"]])
        writer.writerow(["accuracy", format_metric(period_metrics["accuracy"])])
        writer.writerow(["precision", format_metric(period_metrics["precision"])])
        writer.writerow(["recall", format_metric(period_metrics["recall"])])
        writer.writerow(["specificity", format_metric(period_metrics["specificity"])])
        writer.writerow(["f1", format_metric(period_metrics["f1"])])

        if second_metrics is not None:
            writer.writerow([])
            writer.writerow(["SECOND EVALUATE"])
            writer.writerow(["metric", "value"])
            writer.writerow(["TP", second_metrics["TP"]])
            writer.writerow(["TN", second_metrics["TN"]])
            writer.writerow(["FP", second_metrics["FP"]])
            writer.writerow(["FN", second_metrics["FN"]])
            writer.writerow(["n_total", second_metrics["n_total"]])
            writer.writerow(["accuracy", format_metric(second_metrics["accuracy"])])
            writer.writerow(["precision", format_metric(second_metrics["precision"])])
            writer.writerow(["recall", format_metric(second_metrics["recall"])])
            writer.writerow(["specificity", format_metric(second_metrics["specificity"])])
            writer.writerow(["f1", format_metric(second_metrics["f1"])])

    print(f"Results saved to eval_{name}.csv")


# Orquestra a avaliação completa de uma gravação.
def evaluate_recording(video_name, predictions_path, periods_path, verbose=False):
    predictions = load_predictions(predictions_path)
    periods = load_periods(periods_path)

    n_periods = len(periods)
    n_positive = 0
    for period in periods:
        if period["ground_truth"] == 1:
            n_positive += 1
    n_negative = n_periods - n_positive

    period_details, period_real, period_pred = evaluate_by_period(predictions, periods)

    period_counts = count_confusion_values(period_real, period_pred)
    period_metrics = compute_metrics(
        period_counts["tp"], period_counts["tn"],
        period_counts["fp"], period_counts["fn"],
    )

    # Avaliação por segundo só faz sentido em vídeos com uma única classe.
    second_metrics = None
    if is_single_class(periods):
        second_real, second_pred = evaluate_by_second(predictions, periods)
        second_counts = count_confusion_values(second_real, second_pred)
        second_metrics = compute_metrics(
            second_counts["tp"], second_counts["tn"],
            second_counts["fp"], second_counts["fn"],
        )

    if verbose:
        print(f"Video: {video_name}")
        print(f"Periods: {n_periods}  positives: {n_positive}  negatives: {n_negative}")
        print("")
        print_metrics_block("Period evaluate", period_metrics)
        if second_metrics is not None:
            print("")
            print_metrics_block("Second evaluate", second_metrics)
        print("")

    save_results_csv(video_name, period_details, period_metrics, second_metrics)

    return {
        "video_name": video_name,
        "period_real": period_real,
        "period_pred": period_pred,
    }


# Agrega os resultados de todas as gravações e calcula as métricas globais de período.
def evaluate_all_recordings(all_results):
    all_period_real = []
    all_period_pred = []

    for result in all_results:
        for label in result["period_real"]:
            all_period_real.append(label)
        for label in result["period_pred"]:
            all_period_pred.append(label)

    n_videos = len(all_results)
    print(f"Global evaluation: {n_videos} recordings")
    print("")

    period_counts = count_confusion_values(all_period_real, all_period_pred)
    period_metrics = compute_metrics(
        period_counts["tp"], period_counts["tn"],
        period_counts["fp"], period_counts["fn"],
    )

    print_metrics_block("Global period evaluate", period_metrics)
    print("")

    save_results_csv("GLOBAL", None, period_metrics)


# Descobre automaticamente todos os ficheiros de previsões completas e os timeframes correspondentes.
def find_recordings_for_global_evaluation():
    # Constrói o mapeamento de nome base do timeframes para caminho completo.
    timeframes_map = {}
    for tf_file in os.listdir(TIMEFRAMES_DIR):
        if tf_file.endswith(".csv") and tf_file.startswith("timeframes_"):
            name_part = tf_file[len("timeframes_"):-len(".csv")]
            timeframes_map[name_part] = os.path.join(TIMEFRAMES_DIR, tf_file)

    recordings = []
    pattern = os.path.join(RESULTS, "predictions_*.csv")
    for pred_file in sorted(glob.glob(pattern)):
        file_name = os.path.basename(pred_file)

        # Ignora ficheiros de segmento (ex: predictions_29-06-23_seg_60-120.csv).
        if "_seg_" in file_name:
            continue

        base_name = file_name[len("predictions_"):-len(".csv")]

        # Tenta correspondência exata primeiro, depois por substring.
        periods_path = None
        if base_name in timeframes_map:
            periods_path = timeframes_map[base_name]
        else:
            matches = []
            for tf_name in timeframes_map:
                if tf_name in base_name:
                    matches.append(tf_name)

            if len(matches) == 1:
                periods_path = timeframes_map[matches[0]]
            elif len(matches) > 1:
                print(f"Warning: multiple timeframes match {base_name}: {matches}")
            else:
                print(f"Warning: no timeframes found for {base_name}")

        if periods_path is not None:
            recordings.append((base_name, pred_file, periods_path))

    return recordings


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Asian hornet detection model predictions."
    )
    parser.add_argument(
        "--predictions",
        help="Predictions CSV file in results/ (e.g. predictions_29-06-23.csv)",
    )
    parser.add_argument(
        "--periods",
        help="Timeframes CSV file in data_timeframes/ (e.g. timeframes_29-06.csv)",
    )
    args = parser.parse_args()

    if args.predictions is not None and args.periods is not None:
        # Avalia uma gravação ou segmento específico, com output detalhado no terminal.
        predictions_path = os.path.join(RESULTS, args.predictions)
        periods_path = os.path.join(TIMEFRAMES_DIR, args.periods)

        base_name = args.predictions
        if base_name.startswith("predictions_"):
            base_name = base_name[len("predictions_"):]
        if base_name.endswith(".csv"):
            base_name = base_name[:-len(".csv")]

        evaluate_recording(base_name, predictions_path, periods_path, verbose=True)

    elif args.predictions is None and args.periods is None:
        # Comportamento por defeito: avaliação global de todas as gravações completas.
        recordings = find_recordings_for_global_evaluation()

        if len(recordings) == 0:
            print("No recordings found in results/.")
            return

        # Mostra a lista de ficheiros encontrados para confirmação.
        print("Recordings found:")
        for base_name, pred_file, periods_path in recordings:
            tf_name = os.path.basename(periods_path)
            print(f"  {base_name:<20}  →  {tf_name}")
        print("")

        all_results = []
        for base_name, predictions_path, periods_path in recordings:
            result = evaluate_recording(base_name, predictions_path, periods_path, verbose=False)
            all_results.append(result)

        evaluate_all_recordings(all_results)

    else:
        print("Error: provide both --predictions and --periods, or neither for global evaluation.")
        parser.print_help()


if __name__ == "__main__":
    main()
