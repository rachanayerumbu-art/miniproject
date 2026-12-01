
import numpy as np

from update_defense import detect_suspicious_updates


def main():
    rng = np.random.default_rng(42)

    updates = {}

    # Four clients send ordinary, similarly sized updates.
    for client_id in range(1, 5):
        updates[f"client{client_id}"] = {
            "coef": rng.normal(0, 0.01, size=(1, 8)),
            "intercept": rng.normal(0, 0.01, size=1),
        }

    # Simulate one client sending an unusually large update.
    updates["client5"] = {
        "coef": rng.normal(0, 0.01, size=(1, 8)) * 100,
        "intercept": rng.normal(0, 0.01, size=1) * 100,
    }

    accepted, rejected, norms, threshold = detect_suspicious_updates(
        updates
    )

    print("Client update norms:")
    for client_id, norm in norms.items():
        print(f"{client_id}: {norm:.6f}")

    print(f"\nDetection threshold: {threshold:.6f}")
    print("Accepted clients:", accepted)
    print("Rejected clients:", rejected)

    assert "client5" in rejected, (
        "The simulated malicious client was not detected."
    )

    print("\nSecurity module test passed.")


if __name__ == "__main__":
    main()
