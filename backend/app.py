
import sys
import csv
import io
import json
import threading
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"

sys.path.insert(0, str(PROJECT_DIR))

import federated_learning as fl
from energy_config import CLIENT_CONFIG


app = Flask(__name__)

STATE_FILE = PROJECT_DIR / "live_training_state.json"

NUMBER_OF_CLIENTS = 5
TOTAL_ROUNDS = fl.ROUNDS

state_lock = threading.RLock()
training_thread = None


# ---------------------------------------------------------
# INITIAL LIVE STATE
# ---------------------------------------------------------

def empty_state():

    return {
        "status": "Idle",
        "current_round": 0,
        "total_rounds": TOTAL_ROUNDS,
        "attack_type": "none",
        "malicious_clients": [],
        "energy_aware": False,
        "security_aware": True,

        "round_metrics": [],
        "client_updates": [],
        "energy_history": [],
        "events": [],

        "attack_summary": {
            "malicious_updates": 0,
            "malicious_blocked": 0,
            "honest_updates": 0,
            "honest_rejected": 0,
            "blocking_rate": None,
            "false_rejection_rate": None
        },

        "final_metrics": {},
        "traffic_batches": [],
        "client_traffic_results": [],
        "traffic_summary": {
            "records_processed": 0,
            "normal_detected": 0,
            "ddos_detected": 0,
            "malicious_detected": 0,
            "mean_confidence": None,
            "source": "No experiment executed",
        },
        "error": None,
        "updated_at": None
    }


state = empty_state()


def update_timestamp():
    state["updated_at"] = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )


def save_state():

    with state_lock:

        update_timestamp()
        # OneDrive-backed folders may deny atomic .tmp-to-.json replacement.
        # Direct JSON writes remain visible to the API and avoid that failure.
        with open(STATE_FILE, "w", encoding="utf-8") as file:
            json.dump(state, file, indent=2, allow_nan=False)


def add_event(event_type, message, details=None):

    with state_lock:

        state["events"].append({
            "time": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "type": event_type,
            "message": message,
            "details": details or {}
        })

        # Keep the most recent 500 events.
        state["events"] = state["events"][-500:]

        save_state()


def get_state():

    with state_lock:
        return deepcopy(state)


# ---------------------------------------------------------
# SECURITY SUMMARY
# ---------------------------------------------------------

def calculate_attack_summary():

    updates = state["client_updates"]

    malicious_updates = [
        row for row in updates
        if row["is_malicious"]
    ]

    honest_updates = [
        row for row in updates
        if not row["is_malicious"]
    ]

    malicious_blocked = sum(
        row["status"] == "Rejected"
        for row in malicious_updates
    )

    honest_rejected = sum(
        row["status"] == "Rejected"
        for row in honest_updates
    )

    malicious_total = len(malicious_updates)
    honest_total = len(honest_updates)

    state["attack_summary"] = {
        "malicious_updates": malicious_total,
        "malicious_blocked": malicious_blocked,
        "honest_updates": honest_total,
        "honest_rejected": honest_rejected,

        "blocking_rate": (
            malicious_blocked / malicious_total
            if malicious_total else None
        ),

        "false_rejection_rate": (
            honest_rejected / honest_total
            if honest_total else None
        )
    }


# ---------------------------------------------------------
# TRAINING WORKER
# ---------------------------------------------------------

def run_training(config):

    global training_thread

    try:

        with state_lock:

            state.clear()
            state.update(empty_state())

            state["status"] = "Loading data"
            state["attack_type"] = config["attack"]
            state["malicious_clients"] = config["malicious_clients"]
            state["energy_aware"] = config["energy_aware"]
            state["security_aware"] = config["security_aware"]

            save_state()

        add_event(
            "system",
            "Federated learning experiment started."
        )

        # Load the real project datasets.
        add_event(
            "data",
            "Loading five IoT client datasets and independent test data."
        )

        client_data, X_test, y_test = fl.prepare_data()

        add_event(
            "data",
            "Training and independent test data loaded.",
            {
                "clients": len(client_data),
                "training_records": sum(
                    len(y) for _, y in client_data
                ),
                "test_records": len(y_test)
            }
        )

        # -------------------------------------------------
        # ROUND TRACKING FOR ACTUAL TRAINING EVENTS
        # -------------------------------------------------

        round_counter = {"value": 0}

        energy_totals = {
            client: 0.0 for client in CLIENT_CONFIG
        }

        original_detector = fl.detect_suspicious_updates
        original_metrics = fl.calculate_metrics
        original_charge = fl.charge_clients

        # -------------------------------------------------
        # INTERCEPT REAL SECURITY DETECTION
        # -------------------------------------------------

        def monitored_detector(client_updates, *args, **kwargs):

            accepted, rejected, norms, threshold = (
                original_detector(
                    client_updates,
                    *args,
                    **kwargs
                )
            )

            round_counter["value"] += 1
            round_no = round_counter["value"]

            add_event(
                "transfer",
                f"Round {round_no}: client updates received by server."
            )

            with state_lock:

                state["current_round"] = round_no
                state["status"] = "Running"

                for client_id, update in client_updates.items():

                    is_malicious = (
                        config["attack"] != "none"
                        and client_id in config["malicious_clients"]
                    )

                    status = (
                        "Accepted"
                        if client_id in accepted
                        else "Rejected"
                    )

                    norm = float(norms.get(client_id, 0.0))

                    row = {
                        "round": round_no,
                        "client": client_id,
                        "norm": norm,
                        "threshold": float(threshold),
                        "status": status,
                        "attack_type": (
                            config["attack"]
                            if is_malicious else "none"
                        ),
                        "is_malicious": bool(is_malicious)
                    }

                    state["client_updates"].append(row)

                    if status == "Rejected":

                        add_event(
                            "blocked",
                            f"{client_id} update rejected.",
                            row
                        )

                    else:

                        add_event(
                            "accepted",
                            f"{client_id} update accepted.",
                            row
                        )

                calculate_attack_summary()
                save_state()

            return accepted, rejected, norms, threshold

        # -------------------------------------------------
        # INTERCEPT REAL ROUND METRICS
        # -------------------------------------------------

        def monitored_metrics(y_true, predictions):

            metrics = original_metrics(
                y_true,
                predictions
            )

            with state_lock:

                completed_rounds = len(
                    state["round_metrics"]
                )

                if completed_rounds < TOTAL_ROUNDS:

                    round_no = completed_rounds + 1

                    row = {
                        "round": round_no,
                        "accuracy": float(metrics["Accuracy"]),
                        "precision": float(metrics["Precision"]),
                        "recall": float(metrics["Recall"]),
                        "f1": float(metrics["F1_Score"]),
                        "false_positive_rate": float(
                            metrics["False_Positive_Rate"]
                        )
                    }

                    state["round_metrics"].append(row)

                    add_event(
                        "metrics",
                        f"Round {round_no} evaluation completed.",
                        row
                    )

                else:

                    state["final_metrics"] = {
                        key: float(value)
                        for key, value in metrics.items()
                    }

                save_state()

            return metrics

        # -------------------------------------------------
        # INTERCEPT REAL ENERGY CHARGES
        # -------------------------------------------------

        def monitored_charge(selected_clients, energy_state):

            costs = original_charge(
                selected_clients,
                energy_state
            )

            with state_lock:

                current_round = max(
                    1,
                    round_counter["value"] + 1
                )

                for client_id, cost in costs.items():

                    energy_totals[client_id] += float(cost)

                    add_event(
                        "energy",
                        f"{client_id} energy usage recorded.",
                        {
                            "round": current_round,
                            "client": client_id,
                            "energy_used": float(cost),
                            "energy_remaining": float(
                                energy_state[client_id]
                            )
                        }
                    )

                round_entry = next(
                    (
                        item for item in state["energy_history"]
                        if item["round"] == current_round
                    ),
                    None
                )

                if round_entry is None:

                    round_entry = {
                        "round": current_round,
                        "total_energy": 0.0,
                        "client_energy": {}
                    }

                    state["energy_history"].append(
                        round_entry
                    )

                for client_id, cost in costs.items():

                    round_entry["total_energy"] += float(cost)

                    round_entry["client_energy"][client_id] = (
                        energy_totals[client_id]
                    )

                save_state()

            return costs

        # -------------------------------------------------
        # TEMPORARILY CONNECT MONITORS TO EXISTING MODEL
        # -------------------------------------------------

        fl.detect_suspicious_updates = monitored_detector
        fl.calculate_metrics = monitored_metrics
        fl.charge_clients = monitored_charge

        try:

            add_event(
                "security",
                "Security-aware update validation enabled."
            )

            result = fl.run_federated_experiment(
                client_data,
                X_test,
                y_test,

                energy_aware=config["energy_aware"],

                # Energy is tracked for every web experiment.
                track_energy=True,

                # The web experiment always applies update validation.
                security_aware=config["security_aware"],

                attack_type=config["attack"],

                malicious_clients=config["malicious_clients"],

                attack_scale=config["attack_scale"]
            )

        finally:

            # Restore original functions even if training fails.
            fl.detect_suspicious_updates = original_detector
            fl.calculate_metrics = original_metrics
            fl.charge_clients = original_charge

        # -------------------------------------------------
        # SAVE FINAL RESULTS
        # -------------------------------------------------

        with state_lock:

            state["final_metrics"] = {
                key: float(value)
                for key, value in result["final_metrics"].items()
            }

            state["security_rows"] = result["security_rows"]
            state["attack_rows"] = result["attack_rows"]
            state["participation_rows"] = result["participation_rows"]
            state["traffic_batches"] = result["traffic_batches"]
            state["client_traffic_results"] = result["client_traffic_results"]

            if result["traffic_batches"]:
                batch = result["traffic_batches"][0]
                state["traffic_summary"] = {
                    "records_processed": batch["records_processed"],
                    "normal_detected": batch["predicted_normal"],
                    "ddos_detected": batch["predicted_ddos"],
                    "malicious_detected": batch["predicted_ddos"],
                    "mean_confidence": batch["mean_confidence"],
                    "source": batch["source"],
                }

            calculate_attack_summary()

            state["status"] = "Completed"

            save_state()

        add_event(
            "complete",
            "Federated learning experiment completed successfully.",
            {
                "rounds": len(result["round_metrics"]),
                "final_metrics": state["final_metrics"]
            }
        )

    except Exception as error:

        with state_lock:

            state["status"] = "Error"
            state["error"] = str(error)

            save_state()

        add_event(
            "error",
            "Training failed.",
            {"error": str(error)}
        )


# ---------------------------------------------------------
# FRONTEND ROUTES
# ---------------------------------------------------------

@app.route("/")
def home():

    if not (FRONTEND_DIR / "index.html").exists():

        return (
            "Frontend files are missing. "
            "Create frontend/index.html first.",
            404
        )

    return send_from_directory(
        FRONTEND_DIR,
        "index.html"
    )


@app.route("/<path:filename>")
def frontend_files(filename):

    return send_from_directory(
        FRONTEND_DIR,
        filename
    )


# ---------------------------------------------------------
# API: HEALTH
# ---------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "status": "online",
        "clients": NUMBER_OF_CLIENTS,
        "rounds": TOTAL_ROUNDS
    })


# ---------------------------------------------------------
# API: GET LIVE STATE
# ---------------------------------------------------------

@app.route("/api/state", methods=["GET"])
def api_state():

    return jsonify(get_state())


# ---------------------------------------------------------
# API: START EXPERIMENT
# ---------------------------------------------------------

@app.route("/api/start", methods=["POST"])
def start_experiment():

    global training_thread

    if training_thread and training_thread.is_alive():

        return jsonify({
            "error": "An experiment is already running."
        }), 409

    body = request.get_json(silent=True) or {}

    attack = body.get("attack", "none")

    allowed_attacks = {
        "none",
        "scale",
        "sign_flip"
    }

    if attack not in allowed_attacks:

        return jsonify({
            "error": "Invalid attack type."
        }), 400

    malicious_clients = body.get(
        "malicious_clients",
        []
    )

    if not isinstance(malicious_clients, list):

        return jsonify({
            "error": "malicious_clients must be a list."
        }), 400

    valid_clients = {
        f"client{i}"
        for i in range(1, NUMBER_OF_CLIENTS + 1)
    }

    if not set(malicious_clients).issubset(valid_clients):

        return jsonify({
            "error": "Invalid client ID supplied."
        }), 400

    if attack == "none":
        malicious_clients = []

    elif not malicious_clients:

        return jsonify({
            "error": "Select at least one malicious client."
        }), 400

    try:

        attack_scale = float(
            body.get("attack_scale", 50.0)
        )

    except (TypeError, ValueError):

        return jsonify({
            "error": "Attack scale must be numeric."
        }), 400

    if attack_scale <= 0:

        return jsonify({
            "error": "Attack scale must be greater than zero."
        }), 400

    energy_aware = bool(
        body.get("energy_aware", False)
    )

    security_aware = bool(
        body.get("security_aware", True)
    )

    config = {
        "attack": attack,
        "malicious_clients": malicious_clients,
        "attack_scale": attack_scale,
        "energy_aware": energy_aware,
        "security_aware": security_aware
    }

    with state_lock:

        state.clear()
        state.update(empty_state())

        state["status"] = "Starting"
        state["attack_type"] = attack
        state["malicious_clients"] = malicious_clients
        state["energy_aware"] = energy_aware
        state["security_aware"] = security_aware

        save_state()

    training_thread = threading.Thread(
        target=run_training,
        args=(config,),
        daemon=True
    )

    training_thread.start()

    return jsonify({
        "message": "Experiment started.",
        "configuration": config
    }), 202


# ---------------------------------------------------------
# API: DOWNLOAD CSV REPORT
# ---------------------------------------------------------

@app.route("/api/report.csv", methods=["GET"])
def download_csv_report():

    data = get_state()

    if data["status"] != "Completed":

        return jsonify({
            "error": "Complete an experiment before downloading its report."
        }), 409

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Round",
        "Client",
        "Update Norm",
        "Threshold",
        "Attack Type",
        "Malicious",
        "Security Status"
    ])

    for row in data.get("client_updates", []):

        writer.writerow([
            row["round"],
            row["client"],
            row["norm"],
            row["threshold"],
            row["attack_type"],
            row["is_malicious"],
            row["status"]
        ])

    output.seek(0)

    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="federated_security_report.csv"
    )


# ---------------------------------------------------------
# API: DOWNLOAD JSON REPORT
# ---------------------------------------------------------

@app.route("/api/report.json", methods=["GET"])
def download_json_report():

    data = get_state()

    if data["status"] != "Completed":

        return jsonify({
            "error": "Complete an experiment before downloading its report."
        }), 409

    return send_file(
        io.BytesIO(
            json.dumps(data, indent=2).encode("utf-8")
        ),
        mimetype="application/json",
        as_attachment=True,
        download_name="federated_security_report.json"
    )


# ---------------------------------------------------------
# API: RESET EXPERIMENT
# ---------------------------------------------------------

@app.route("/api/reset", methods=["POST"])
def reset_experiment():

    if training_thread and training_thread.is_alive():

        return jsonify({
            "error": "Cannot reset while training is running."
        }), 409

    with state_lock:

        state.clear()
        state.update(empty_state())

        save_state()

    return jsonify({
        "message": "Experiment state reset."
    })


# ---------------------------------------------------------
# START FLASK
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 55)
    print("FEDERATED IOT SECURITY BACKEND")
    print("=" * 55)

    print("Project directory:", PROJECT_DIR)
    print("Frontend directory:", FRONTEND_DIR)
    print("State file:", STATE_FILE)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
