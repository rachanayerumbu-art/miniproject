
"""Leave-One-Client-Out robust validation for federated updates.

Detection signals:
1. L2 update norm using a robust median/MAD threshold.
2. Cosine similarity against a reference built from OTHER clients.
3. Distance from that leave-one-out reference.

Public return format remains compatible with federated_learning.py:

    accepted, rejected, norms, norm_threshold
"""

import numpy as np


def _flatten_update(update):
    """Convert an update dictionary into a finite 1-D vector."""

    try:
        if not isinstance(update, dict):
            return None

        if "coef" not in update or "intercept" not in update:
            return None

        coef = np.asarray(update["coef"], dtype=float).ravel()
        intercept = np.asarray(update["intercept"], dtype=float).ravel()

        vector = np.concatenate([coef, intercept])

        if vector.size == 0 or not np.all(np.isfinite(vector)):
            return None

        return vector

    except (TypeError, ValueError, KeyError):
        return None


def calculate_update_norm(update):
    """Calculate the L2 norm of an update."""

    vector = _flatten_update(update)

    if vector is None:
        return float("inf")

    return float(np.linalg.norm(vector))


def _cosine_similarity(left, right):
    """Calculate cosine similarity between two vectors."""

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)

    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)

    if left_norm == 0 or right_norm == 0:
        return 0.0

    return float(
        np.dot(left, right) / (left_norm * right_norm)
    )


def _robust_upper_threshold(
    values,
    multiplier=3.0,
    minimum_factor=1.5,
):
    """Calculate an upper threshold using median and MAD."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return float("inf")

    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))

    robust_sigma = 1.4826 * mad

    statistical_threshold = (
        median + multiplier * robust_sigma
    )

    minimum_threshold = median * minimum_factor

    return float(
        max(statistical_threshold, minimum_threshold)
    )


def detect_suspicious_updates(
    client_updates,
    multiplier=3.0,
    cosine_threshold=-0.25,
    deviation_multiplier=2.5,
    minimum_clients_for_direction=4,
    diagnostics=True,
):
    """Detect suspicious updates using leave-one-out references.

    Each client's directional reference is calculated from the
    other valid clients, excluding that client's own update.

    Returns:
        accepted: List of accepted client IDs.
        rejected: List of rejected client IDs.
        norms: Dictionary of update norms.
        norm_threshold: Calculated norm threshold.
    """

    if not isinstance(client_updates, dict) or not client_updates:
        return [], [], {}, float("inf")

    client_ids = list(client_updates.keys())

    vectors = {}
    norms = {}
    reasons = {}

    # ---------------------------------------------------------
    # STEP 1: Flatten updates and calculate norms
    # ---------------------------------------------------------

    for client_id in client_ids:

        vector = _flatten_update(client_updates[client_id])

        vectors[client_id] = vector

        if vector is None:
            norms[client_id] = float("inf")
            reasons[client_id] = [
                "Invalid or non-finite update"
            ]
        else:
            norms[client_id] = float(
                np.linalg.norm(vector)
            )
            reasons[client_id] = []

    valid_clients = [
        client_id
        for client_id in client_ids
        if vectors[client_id] is not None
    ]

    # ---------------------------------------------------------
    # STEP 2: Verify update dimensions
    # ---------------------------------------------------------

    dimensions = {
        vectors[client_id].size
        for client_id in valid_clients
    }

    if len(dimensions) > 1:

        for client_id in valid_clients:

            vectors[client_id] = None
            norms[client_id] = float("inf")

            reasons[client_id].append(
                "Update dimension does not match other clients"
            )

        valid_clients = []

    # ---------------------------------------------------------
    # STEP 3: Calculate norm threshold
    # ---------------------------------------------------------

    valid_norms = [
        norms[client_id]
        for client_id in valid_clients
    ]

    norm_threshold = _robust_upper_threshold(
        valid_norms,
        multiplier=multiplier,
        minimum_factor=1.5,
    )

    norm_flags = {}

    for client_id in client_ids:

        norm_flags[client_id] = (
            vectors[client_id] is None
            or norms[client_id] > norm_threshold
        )

        if (
            norm_flags[client_id]
            and vectors[client_id] is not None
        ):
            reasons[client_id].append(
                "Update norm exceeded the norm threshold"
            )

    # ---------------------------------------------------------
    # STEP 4: Leave-One-Client-Out reference calculation
    # ---------------------------------------------------------

    cosine_values = {
        client_id: None
        for client_id in client_ids
    }

    deviations = {
        client_id: None
        for client_id in client_ids
    }

    deviation_threshold = float("inf")

    directional_flags = {
        client_id: False
        for client_id in client_ids
    }

    reference_vectors = {}

    if len(valid_clients) >= minimum_clients_for_direction:

        for client_id in valid_clients:

            # IMPORTANT:
            # Exclude the current client when creating
            # its reference update.

            other_clients = [
                other_id
                for other_id in valid_clients
                if other_id != client_id
            ]

            if not other_clients:
                continue

            other_matrix = np.vstack([
                vectors[other_id]
                for other_id in other_clients
            ])

            reference = np.median(
                other_matrix,
                axis=0,
            )

            reference_vectors[client_id] = reference

            similarity = _cosine_similarity(
                vectors[client_id],
                reference,
            )

            deviation = float(
                np.linalg.norm(
                    vectors[client_id] - reference
                )
            )

            cosine_values[client_id] = similarity
            deviations[client_id] = deviation

        # -----------------------------------------------------
        # STEP 5: Calculate deviation threshold
        # -----------------------------------------------------

        valid_deviations = [
            deviations[client_id]
            for client_id in valid_clients
            if deviations[client_id] is not None
        ]

        deviation_threshold = _robust_upper_threshold(
            valid_deviations,
            multiplier=deviation_multiplier,
            minimum_factor=1.5,
        )

        # -----------------------------------------------------
        # STEP 6: Apply directional checks
        # -----------------------------------------------------

        for client_id in valid_clients:

            similarity = cosine_values[client_id]
            deviation = deviations[client_id]

            if similarity is None or deviation is None:
                continue

            # Preserve the existing AND condition.
            directional_flags[client_id] = (
                similarity < cosine_threshold
                and deviation > deviation_threshold
            )

            if directional_flags[client_id]:

                reasons[client_id].append(
                    "Cosine similarity and deviation checks failed"
                )

    # ---------------------------------------------------------
    # STEP 7: Final client decisions
    # ---------------------------------------------------------

    accepted = []
    rejected = []

    for client_id in client_ids:

        is_rejected = (
            norm_flags[client_id]
            or directional_flags[client_id]
        )

        if is_rejected:
            rejected.append(client_id)
        else:
            accepted.append(client_id)

        if not reasons[client_id]:

            reasons[client_id].append(
                "Passed all enabled validation checks"
            )

    # ---------------------------------------------------------
    # STEP 8: Fallback if all clients are rejected
    # ---------------------------------------------------------

    fallback_client = None

    if not accepted and valid_clients:

        # Select the client with the smallest norm if
        # directional references could not be calculated.

        if not reference_vectors:

            fallback_client = min(
                valid_clients,
                key=lambda client_id: norms[client_id],
            )

        else:

            fallback_candidates = [
                client_id
                for client_id in valid_clients
                if client_id in reference_vectors
            ]

            if fallback_candidates:

                fallback_client = min(
                    fallback_candidates,
                    key=lambda client_id: np.linalg.norm(
                        vectors[client_id]
                        - reference_vectors[client_id]
                    ),
                )

        if fallback_client is not None:

            accepted.append(fallback_client)
            rejected.remove(fallback_client)

            reasons[fallback_client].append(
                "Fallback: closest valid update to its "
                "leave-one-out reference"
            )

    # ---------------------------------------------------------
    # STEP 9: Diagnostic output
    # ---------------------------------------------------------

    if diagnostics:

        print(
            "\n========== LEAVE-ONE-OUT DEFENSE DIAGNOSTICS =========="
        )

        print(
            f"Norm threshold: {norm_threshold:.6f}"
        )

        print(
            f"Deviation threshold: {deviation_threshold:.6f}"
        )

        print(
            f"Cosine threshold: {cosine_threshold}"
        )

        print(
            "Reference method: Median of other clients"
        )

        print("------------------------------------------------------")

        for client_id in client_ids:

            print(f"\nClient: {client_id}")

            norm = norms[client_id]

            if np.isfinite(norm):
                print(f"  Update norm       : {norm:.6f}")
            else:
                print("  Update norm       : INVALID")

            print(
                f"  Norm check failed : {norm_flags[client_id]}"
            )

            similarity = cosine_values[client_id]
            deviation = deviations[client_id]

            if similarity is not None:

                print(
                    f"  Cosine similarity : {similarity:.6f}"
                )

                print(
                    f"  Deviation         : {deviation:.6f}"
                )

                print(
                    f"  Deviation limit   : {deviation_threshold:.6f}"
                )

                print(
                    "  Direction check failed: "
                    f"{directional_flags[client_id]}"
                )

            else:

                print("  Cosine similarity : Not evaluated")
                print("  Deviation         : Not evaluated")
                print("  Direction check   : Not evaluated")

            decision = (
                "REJECTED"
                if client_id in rejected
                else "ACCEPTED"
            )

            print(
                f"  Final decision    : {decision}"
            )

            print("  Reason:")

            for reason in reasons[client_id]:
                print(f"    - {reason}")

        if fallback_client is not None:

            print(
                "\nWARNING: All updates were initially rejected. "
                f"Fallback accepted {fallback_client}."
            )

        print("\nAccepted clients:", accepted)
        print("Rejected clients:", rejected)

        print(
            "======================================================\n"
        )

    return accepted, rejected, norms, norm_threshold


def aggregate_trusted_updates(
    client_updates,
    accepted_clients,
    client_weights=None,
):
    """Weighted-average accepted update vectors."""

    if not accepted_clients:
        raise ValueError(
            "No trusted client updates available."
        )

    trusted_updates = []

    for client_id in accepted_clients:

        if client_id not in client_updates:
            continue

        vector = _flatten_update(
            client_updates[client_id]
        )

        if vector is not None:
            trusted_updates.append(
                (client_id, vector)
            )

    if not trusted_updates:
        raise ValueError(
            "No valid trusted updates available."
        )

    dimensions = {
        vector.size
        for _, vector in trusted_updates
    }

    if len(dimensions) != 1:
        raise ValueError(
            "Trusted updates have incompatible dimensions."
        )

    if client_weights is None:

        weights = np.ones(
            len(trusted_updates),
            dtype=float,
        )

    else:

        weights = np.asarray(
            [
                client_weights.get(client_id, 0.0)
                for client_id, _ in trusted_updates
            ],
            dtype=float,
        )

    if (
        not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or np.sum(weights) <= 0
    ):
        raise ValueError(
            "Client weights must be finite, non-negative, and non-zero."
        )

    weights = weights / np.sum(weights)

    aggregated_vector = np.zeros(
        trusted_updates[0][1].shape,
        dtype=float,
    )

    for weight, (_, vector) in zip(
        weights,
        trusted_updates,
    ):
        aggregated_vector += weight * vector

    return aggregated_vector
