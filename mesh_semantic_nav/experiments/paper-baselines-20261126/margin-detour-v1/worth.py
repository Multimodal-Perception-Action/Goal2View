"""A price for parking-offset tolerance in units of one forward step."""

def worth_switching(old_support, new_support, extra_planned_m, step_m):
    if not 0 <= old_support <= new_support <= 8 or step_m <= 0:
        raise ValueError("invalid offset support or controller step")
    # Each newly tolerable heading gets an equal share of one corrective step.
    credit_m = step_m * (new_support - old_support) / 8
    return new_support > old_support and max(0.0, extra_planned_m) <= credit_m + 1e-6, credit_m

