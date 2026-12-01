import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

from energy_config import CLIENT_CONFIG
from energy_aware_selection import select_clients
from energy_simulator import charge_clients, create_energy_state
from security.update_defense import detect_suspicious_updates


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
CLIENT_DIR = PROJECT_DIR / "CLIENT_DATA"
TEST_FILE = PROJECT_DIR / "data" / "independent_test.csv"

NUMBER_OF_CLIENTS = 5
ROUNDS = 5
LOCAL_EPOCHS = 3
RANDOM_SEED = 42
LABEL_COLUMN = "Label"

ENERGY_LOG_FIELDS = [
    "Round",
    "Client",
    "Participated",
    "Energy_Before",
    "Energy_Used",
    "Energy_Remaining",
]

SECURITY_FIELDS = [
    "Round",
    "Client",
    "Update_Norm",
    "Threshold",
    "Status",
]

ATTACK_FIELDS = [
    "Attack_Type",
    "Round",
    "Client",
    "Is_Malicious",
    "Update_Norm",
    "Security_Status",
]

ROUND_METRIC_FIELDS = [
    "Strategy",
    "Round",
    "Participating_Clients",
    "Energy_Used",
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "False_Positive_Rate",
]

PARTICIPATION_FIELDS = ["Strategy"] + ENERGY_LOG_FIELDS

COMPARISON_SUMMARY_FIELDS = [
    "Strategy",
    "Communication_Rounds",
    "Total_Participations",
    "Total_Simulated_Energy_Used",
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "False_Positive_Rate",
]


# --------------------------------------------------
# DATA LOADING AND PREPROCESSING
# --------------------------------------------------

def load_dataset(file_path):

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Missing '{LABEL_COLUMN}' in {file_path.name}"
        )

    labels = pd.to_numeric(
        df[LABEL_COLUMN],
        errors="coerce",
    )

    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(
            f"{file_path.name} must contain only labels 0 and 1."
        )

    features = df.drop(columns=[LABEL_COLUMN]).apply(
        pd.to_numeric,
        errors="coerce",
    )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    valid_rows = features.notna().all(axis=1)

    features = features.loc[valid_rows].reset_index(drop=True)
    labels = labels.loc[valid_rows].astype(int).reset_index(drop=True)

    if features.empty or features.shape[1] == 0:
        raise ValueError(
            f"No valid feature records in {file_path.name}"
        )

    return features, labels


def prepare_data():

    client_frames = []
    feature_columns = None

    for client_id in range(1, NUMBER_OF_CLIENTS + 1):

        client_file = CLIENT_DIR / f"iot_client_{client_id}.csv"

        X, y = load_dataset(client_file)

        if feature_columns is None:
            feature_columns = list(X.columns)

        elif list(X.columns) != feature_columns:
            raise ValueError(
                f"Feature columns/order differ in {client_file.name}"
            )

        if set(y.unique()) != {0, 1}:
            raise ValueError(
                f"{client_file.name} must contain both classes 0 and 1"
            )

        client_frames.append((X, y))

    X_test, y_test = load_dataset(TEST_FILE)

    if list(X_test.columns) != feature_columns:
        raise ValueError(
            "Independent test feature columns/order "
            "do not match training data"
        )

    X_all_train = pd.concat(
        [X for X, _ in client_frames],
        ignore_index=True,
    )

    scaler = StandardScaler()

    # Fit only on training records.
    scaler.fit(X_all_train)

    scaled_clients = [
        (
            scaler.transform(X),
            y.to_numpy(dtype=int),
        )
        for X, y in client_frames
    ]

    X_test_scaled = scaler.transform(X_test)

    print("Training records:", len(X_all_train))
    print("Independent test records:", len(X_test))
    print("Scaler fitted on training records only.")

    print("\nIndependent test class counts:")

    print(
        y_test.value_counts()
        .sort_index()
        .rename(index={
            0: "Normal",
            1: "DDoS",
        })
    )

    return (
        scaled_clients,
        X_test_scaled,
        y_test.to_numpy(dtype=int),
    )


# --------------------------------------------------
# FEDERATED AGGREGATION
# --------------------------------------------------

def average_client_models(client_models, client_sizes):

    if not client_models or len(client_models) != len(client_sizes):
        raise ValueError(
            "Client models and sizes must match."
        )

    total_size = sum(client_sizes)

    if total_size <= 0:
        raise ValueError(
            "Total client training size must be positive."
        )

    coef = sum(
        model.coef_ * size
        for model, size in zip(client_models, client_sizes)
    ) / total_size

    intercept = sum(
        model.intercept_ * size
        for model, size in zip(client_models, client_sizes)
    ) / total_size

    return coef, intercept


def aggregate_trusted_updates(
    global_model,
    client_updates,
    client_sizes,
    accepted_clients,
):

    if not accepted_clients:
        raise ValueError(
            "No trusted client updates remain."
        )

    total_size = sum(
        client_sizes[client_id]
        for client_id in accepted_clients
    )

    if total_size <= 0:
        raise ValueError(
            "Trusted client data size must be positive."
        )

    avg_coef = sum(
        client_updates[client_id]["coef"]
        * client_sizes[client_id]
        for client_id in accepted_clients
    ) / total_size

    avg_intercept = sum(
        client_updates[client_id]["intercept"]
        * client_sizes[client_id]
        for client_id in accepted_clients
    ) / total_size

    global_model.coef_ += avg_coef
    global_model.intercept_ += avg_intercept

    return global_model


# --------------------------------------------------
# METRICS AND LOGGING
# --------------------------------------------------

def calculate_metrics(y_true, predictions):

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    fpr = (
        fp / (fp + tn)
        if (fp + tn)
        else 0.0
    )

    return {
        "Accuracy": accuracy_score(y_true, predictions),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "F1_Score": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),

        "False_Positive_Rate": fpr,
    }


def build_energy_round_rows(
    round_number,
    energy_before,
    energy_state,
    selected_clients,
    energy_used,
):

    return [
        {
            "Round": round_number,
            "Client": client_id,
            "Participated": client_id in selected_clients,
            "Energy_Before": energy_before[client_id],
            "Energy_Used": energy_used.get(client_id, 0.0),
            "Energy_Remaining": energy_state[client_id],
        }
        for client_id in CLIENT_CONFIG
    ]


def write_new_csv(output_path, fieldnames, rows):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "x",
        newline="",
        encoding="utf-8",
    ) as output_file:

        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def save_log(rows, output_path, fields, description):

    if rows:

        write_new_csv(
            output_path,
            fields,
            rows,
        )

        print(
            f"{description} saved in:",
            output_path,
        )


# --------------------------------------------------
# FEDERATED LEARNING EXPERIMENT
# --------------------------------------------------

def run_federated_experiment(
    client_data,
    X_test,
    y_test,
    energy_aware=False,
    track_energy=False,
    security_aware=False,
    attack_type="none",
    malicious_clients=None,
    attack_scale=50.0,
):

    """Run FedAvg with optional malicious-client attacks."""

    if attack_type not in {
        "none",
        "scale",
        "sign_flip",
    }:
        raise ValueError(
            "attack_type must be none, scale, or sign_flip"
        )

    if attack_scale <= 0:
        raise ValueError(
            "attack_scale must be greater than zero"
        )

    malicious_clients = set(
        malicious_clients or []
    )

    valid_clients = {
        f"client{i}"
        for i in range(1, len(client_data) + 1)
    }

    unknown = malicious_clients - valid_clients

    if unknown:
        raise ValueError(
            f"Unknown malicious clients: {sorted(unknown)}"
        )

    if attack_type == "none" and malicious_clients:
        raise ValueError(
            "Choose an attack type when malicious clients are specified"
        )

    first_X, first_y = client_data[0]

    global_model = SGDClassifier(
        loss="log_loss",
        random_state=RANDOM_SEED,
        max_iter=1000,
        tol=1e-3,
    )

    initial_size = min(100, len(first_X))

    global_model.partial_fit(
        first_X[:initial_size],
        first_y[:initial_size],
        classes=np.array([0, 1]),
    )

    if security_aware and energy_aware:
        strategy = "Security-aware + Energy-aware FedAvg"

    elif security_aware:
        strategy = "Security-aware FedAvg"

    elif energy_aware:
        strategy = "Energy-aware FedAvg"

    else:
        strategy = "Standard FedAvg"

    energy_state = (
        create_energy_state()
        if track_energy
        else None
    )

    client_numbers = {
        f"client{i}": i
        for i in range(1, len(client_data) + 1)
    }

    if track_energy and set(client_numbers) != set(CLIENT_CONFIG):
        raise ValueError(
            "Energy configuration must match loaded training clients"
        )

    participation_rows = []
    round_metrics = []
    security_rows = []
    attack_rows = []

    print(f"\nStarting {strategy}...")

    if attack_type != "none":

        print("  Attack simulation:", attack_type)
        print(
            "  Malicious clients:",
            sorted(malicious_clients),
        )

    # --------------------------------------------------
    # COMMUNICATION ROUNDS
    # --------------------------------------------------

    for round_no in range(1, ROUNDS + 1):

        client_models = []
        client_sizes = []
        client_updates = {}
        update_sizes = {}

        energy_used = {}

        energy_before = (
            energy_state.copy()
            if track_energy
            else {}
        )

        # Client selection.

        if energy_aware:

            selected_clients = select_clients(energy_state)

            selected_client_ids = [
                client_numbers[name]
                for name in selected_clients
            ]

        else:

            selected_client_ids = list(
                range(1, len(client_data) + 1)
            )

            selected_clients = [
                f"client{i}"
                for i in selected_client_ids
            ]

        print(f"\nRound {round_no}/{ROUNDS}")

        print(
            "  Participating clients:",
            selected_client_ids,
        )

        if not selected_client_ids:

            print(
                "  No clients meet the energy threshold; stopping."
            )

            if track_energy:

                participation_rows.extend(
                    build_energy_round_rows(
                        round_no,
                        energy_before,
                        energy_state,
                        selected_clients,
                        energy_used,
                    )
                )

            break

        # --------------------------------------------------
        # LOCAL CLIENT TRAINING
        # --------------------------------------------------

        for client_id in selected_client_ids:

            X_client, y_client = client_data[client_id - 1]

            local_model = SGDClassifier(
                loss="log_loss",
                random_state=RANDOM_SEED + client_id,
            )

            local_model.coef_ = global_model.coef_.copy()

            local_model.intercept_ = (
                global_model.intercept_.copy()
            )

            local_model.classes_ = global_model.classes_.copy()

            local_model.n_features_in_ = (
                global_model.n_features_in_
            )

            rng = np.random.default_rng(
                RANDOM_SEED + round_no * 100 + client_id
            )

            for _ in range(LOCAL_EPOCHS):

                indices = rng.permutation(
                    len(X_client)
                )

                local_model.partial_fit(
                    X_client[indices],
                    y_client[indices],
                )

            client_key = f"client{client_id}"

            # Calculate honest model update.

            coef_update = (
                local_model.coef_ - global_model.coef_
            )

            intercept_update = (
                local_model.intercept_
                - global_model.intercept_
            )

            is_malicious = (
                attack_type != "none"
                and client_key in malicious_clients
            )

            # --------------------------------------------------
            # MALICIOUS CLIENT ATTACK SIMULATION
            # --------------------------------------------------

            if is_malicious and attack_type == "scale":

                # Scale attack.

                coef_update = (
                    coef_update * attack_scale
                )

                intercept_update = (
                    intercept_update * attack_scale
                )

            elif is_malicious and attack_type == "sign_flip":

                # Sign-flipping attack.

                coef_update = -coef_update

                intercept_update = -intercept_update

            # Update local model with submitted parameters.

            local_model.coef_ = (
                global_model.coef_ + coef_update
            )

            local_model.intercept_ = (
                global_model.intercept_ + intercept_update
            )

            client_updates[client_key] = {
                "coef": np.asarray(
                    coef_update,
                    dtype=float,
                ).copy(),

                "intercept": np.asarray(
                    intercept_update,
                    dtype=float,
                ).copy(),
            }

            update_sizes[client_key] = len(X_client)

            client_models.append(local_model)

            client_sizes.append(len(X_client))

            # Energy accounting.

            if track_energy:

                energy_used.update(
                    charge_clients(
                        [client_key],
                        energy_state,
                    )
                )

        # --------------------------------------------------
        # ENERGY RECORDING
        # --------------------------------------------------

        if track_energy:

            participation_rows.extend(
                build_energy_round_rows(
                    round_no,
                    energy_before,
                    energy_state,
                    selected_clients,
                    energy_used,
                )
            )

        # --------------------------------------------------
        # SECURITY-AWARE AGGREGATION
        # --------------------------------------------------

        if security_aware:

            accepted, rejected, norms, threshold = (
                detect_suspicious_updates(client_updates)
            )

            print(
                "  Security threshold:",
                round(threshold, 6),
            )

            print("  Accepted clients:", accepted)
            print("  Rejected clients:", rejected)

            for client_key, norm in norms.items():

                security_rows.append({
                    "Round": round_no,
                    "Client": client_key,
                    "Update_Norm": norm,
                    "Threshold": threshold,
                    "Status": (
                        "Accepted"
                        if client_key in accepted
                        else "Rejected"
                    ),
                })

            aggregate_trusted_updates(
                global_model,
                client_updates,
                update_sizes,
                accepted,
            )

        else:

            # Standard FedAvg.

            global_model.coef_, global_model.intercept_ = (
                average_client_models(
                    client_models,
                    client_sizes,
                )
            )

        # --------------------------------------------------
        # ATTACK LOGGING
        # --------------------------------------------------

        if attack_type != "none":

            round_status = {
                row["Client"]: row["Status"]
                for row in security_rows
                if row["Round"] == round_no
            }

            for client_key, update in client_updates.items():

                norm = float(
                    np.linalg.norm(
                        np.concatenate([
                            update["coef"].ravel(),
                            update["intercept"].ravel(),
                        ])
                    )
                )

                attack_rows.append({
                    "Attack_Type": attack_type,
                    "Round": round_no,
                    "Client": client_key,
                    "Is_Malicious": (
                        client_key in malicious_clients
                    ),
                    "Update_Norm": norm,
                    "Security_Status": round_status.get(
                        client_key,
                        "Not applied",
                    ),
                })

        # --------------------------------------------------
        # ROUND EVALUATION
        # --------------------------------------------------

        predictions = global_model.predict(X_test)

        metrics = calculate_metrics(
            y_test,
            predictions,
        )

        round_metrics.append({
            "Strategy": strategy,
            "Round": round_no,
            "Participating_Clients": len(selected_client_ids),
            "Energy_Used": sum(energy_used.values()),
            **metrics,
        })

        print(
            f"  Accuracy:  {metrics['Accuracy']:.4f}"
        )

        print(
            f"  Precision: {metrics['Precision']:.4f}"
        )

        print(
            f"  Recall:    {metrics['Recall']:.4f}"
        )

        print(
            f"  F1-score:  {metrics['F1_Score']:.4f}"
        )

        print(
            f"  FPR:       {metrics['False_Positive_Rate']:.4f}"
        )

    # --------------------------------------------------
    # FINAL EVALUATION
    # --------------------------------------------------

    final_predictions = global_model.predict(X_test)

    traffic_confidence = None
    if hasattr(global_model, "predict_proba"):
        try:
            traffic_confidence = float(
                np.max(global_model.predict_proba(X_test), axis=1).mean()
            )
        except (AttributeError, ValueError):
            traffic_confidence = None

    from collections import Counter

    predicted_counts = Counter(
        int(value) for value in final_predictions
    )
    actual_counts = Counter(
        int(value) for value in y_test
    )

    traffic_batches = [{
        "batch": 1,
        "records_processed": len(y_test),
        "actual_normal": actual_counts.get(0, 0),
        "actual_ddos": actual_counts.get(1, 0),
        "predicted_normal": predicted_counts.get(0, 0),
        "predicted_ddos": predicted_counts.get(1, 0),
        "mean_confidence": traffic_confidence,
        "source": "Independent test dataset replay",
    }]

    client_traffic_results = []
    for client_id, (X_client, y_client) in enumerate(client_data, start=1):
        client_predictions = global_model.predict(X_client)
        client_confidence = None
        if hasattr(global_model, "predict_proba"):
            try:
                client_confidence = float(
                    np.max(
                        global_model.predict_proba(X_client),
                        axis=1,
                    ).mean()
                )
            except (AttributeError, ValueError):
                client_confidence = None

        client_predicted = Counter(
            int(value) for value in client_predictions
        )
        client_actual = Counter(
            int(value) for value in y_client
        )
        client_traffic_results.append({
            "client": f"client{client_id}",
            "records_processed": len(y_client),
            "actual_normal": client_actual.get(0, 0),
            "actual_ddos": client_actual.get(1, 0),
            "predicted_normal": client_predicted.get(0, 0),
            "predicted_ddos": client_predicted.get(1, 0),
            "mean_confidence": client_confidence,
            "source": "Client dataset replay",
        })

    final_metrics = calculate_metrics(
        y_test,
        final_predictions,
    )

    print(f"\nFinal {strategy} test results")

    for name, value in final_metrics.items():
        print(f"{name}: {value:.4f}")

    print(
        "\nConfusion matrix (rows=actual, columns=predicted):"
    )

    print(
        confusion_matrix(
            y_test,
            final_predictions,
            labels=[0, 1],
        )
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            final_predictions,
            labels=[0, 1],
            target_names=["Normal", "DDoS"],
            zero_division=0,
        )
    )

    return {
        "strategy": strategy,
        "participation_rows": participation_rows,
        "round_metrics": round_metrics,
        "security_rows": security_rows,
        "attack_rows": attack_rows,
        "final_metrics": final_metrics,
        "traffic_batches": traffic_batches,
        "client_traffic_results": client_traffic_results,
    }


# --------------------------------------------------
# COMPARISON RESULTS
# --------------------------------------------------

def save_comparison_results(results, results_dir):

    results_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    participation_rows = []
    metric_rows = []
    summary_rows = []

    for result in results:

        strategy = result["strategy"]

        participation_rows.extend(
            {
                "Strategy": strategy,
                **row,
            }
            for row in result["participation_rows"]
        )

        metric_rows.extend(
            result["round_metrics"]
        )

        summary_rows.append({
            "Strategy": strategy,

            "Communication_Rounds": len(
                result["round_metrics"]
            ),

            "Total_Participations": sum(
                row["Participated"]
                for row in result["participation_rows"]
            ),

            "Total_Simulated_Energy_Used": sum(
                row["Energy_Used"]
                for row in result["participation_rows"]
            ),

            **result["final_metrics"],
        })

    write_new_csv(
        results_dir / "participation.csv",
        PARTICIPATION_FIELDS,
        participation_rows,
    )

    write_new_csv(
        results_dir / "round_metrics.csv",
        ROUND_METRIC_FIELDS,
        metric_rows,
    )

    write_new_csv(
        results_dir / "comparison_summary.csv",
        COMPARISON_SUMMARY_FIELDS,
        summary_rows,
    )

    print("\nComparison summary:")

    print(
        pd.DataFrame(summary_rows).to_string(index=False)
    )

    print(
        "Comparison files saved in:",
        results_dir,
    )


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Security-aware and energy-efficient "
            "federated learning for IoT intrusion detection."
        )
    )

    parser.add_argument(
        "--energy-aware",
        action="store_true",
        help="Enable energy-aware client selection",
    )

    parser.add_argument(
        "--security-aware",
        action="store_true",
        help="Enable multi-signal update validation (norm, direction, and deviation)",
    )

    parser.add_argument(
        "--compare-energy",
        action="store_true",
        help="Compare standard and energy-aware FedAvg",
    )

    parser.add_argument(
        "--energy-log",
        type=Path,
        default=PROJECT_DIR / "energy_federated_rounds.csv",
    )

    parser.add_argument(
        "--security-log",
        type=Path,
        default=PROJECT_DIR / "security_round_log.csv",
    )

    parser.add_argument(
        "--attack",
        choices=["none", "scale", "sign_flip"],
        default="none",
        help="Select malicious-client attack",
    )

    parser.add_argument(
        "--malicious-clients",
        nargs="+",
        default=["client5"],
        help="Malicious client IDs, e.g. client4 client5",
    )

    parser.add_argument(
        "--attack-scale",
        type=float,
        default=50.0,
        help="Update multiplier for scale attack",
    )

    parser.add_argument(
        "--attack-log",
        type=Path,
        default=PROJECT_DIR / "attack_simulation_log.csv",
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_DIR / "week3_energy_comparison",
    )

    args = parser.parse_args()

    if (
        args.attack == "none"
        and args.malicious_clients != ["client5"]
    ):
        parser.error(
            "Use --attack scale or --attack sign_flip "
            "with --malicious-clients"
        )

    if args.attack_scale <= 0:
        parser.error(
            "--attack-scale must be greater than zero"
        )

    if args.compare_energy and (
        args.energy_aware
        or args.security_aware
        or args.attack != "none"
    ):
        parser.error(
            "--compare-energy cannot be combined with "
            "energy, security, or attack options"
        )

    energy_log = args.energy_log.resolve()
    security_log = args.security_log.resolve()
    attack_log = args.attack_log.resolve()
    results_dir = args.results_dir.resolve()

    if args.energy_aware and energy_log.exists():
        raise FileExistsError(
            f"Energy log already exists: {energy_log}. "
            "Choose another --energy-log path."
        )

    if args.security_aware and security_log.exists():
        raise FileExistsError(
            f"Security log already exists: {security_log}. "
            "Choose another --security-log path."
        )

    if args.attack != "none" and attack_log.exists():
        raise FileExistsError(
            f"Attack log already exists: {attack_log}. "
            "Choose another --attack-log path."
        )

    if args.compare_energy and results_dir.exists():
        raise FileExistsError(
            f"Results directory already exists: {results_dir}. "
            "Choose another --results-dir path."
        )

    print(
        "Loading client training and independent test data..."
    )

    client_data, X_test, y_test = prepare_data()

    print("\nClient training distributions:")

    for client_id, (_, y_client) in enumerate(
        client_data,
        start=1,
    ):

        print(
            f"Client {client_id}: "
            f"Normal={(y_client == 0).sum()}, "
            f"DDoS={(y_client == 1).sum()}, "
            f"Total={len(y_client)}"
        )

    if args.compare_energy:

        results = [
            run_federated_experiment(
                client_data,
                X_test,
                y_test,
                track_energy=True,
            ),

            run_federated_experiment(
                client_data,
                X_test,
                y_test,
                energy_aware=True,
                track_energy=True,
            ),
        ]

        save_comparison_results(
            results,
            results_dir,
        )

        return

    result = run_federated_experiment(
        client_data,
        X_test,
        y_test,
        energy_aware=args.energy_aware,
        track_energy=args.energy_aware,
        security_aware=args.security_aware,
        attack_type=args.attack,
        malicious_clients=(
            args.malicious_clients
            if args.attack != "none"
            else []
        ),
        attack_scale=args.attack_scale,
    )

    print("\nFederated learning completed.")

    print("Training source: CLIENT_DATA")
    print("Evaluation source: data/independent_test.csv")
    print("Clients:", NUMBER_OF_CLIENTS)
    print("Communication rounds:", ROUNDS)
    print("Local epochs:", LOCAL_EPOCHS)

    if args.energy_aware:

        save_log(
            result["participation_rows"],
            energy_log,
            ENERGY_LOG_FIELDS,
            "Energy results",
        )

    if args.security_aware:

        save_log(
            result["security_rows"],
            security_log,
            SECURITY_FIELDS,
            "Security results",
        )

    if args.attack != "none":

        save_log(
            result["attack_rows"],
            attack_log,
            ATTACK_FIELDS,
            "Attack simulation results",
        )


if __name__ == "__main__":
    main()