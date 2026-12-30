"""Declaration of the evaluation: where the inputs come from and what outputs are compared with.

Every evaluation of an ensemble writes this declaration next to its numbers, so a reader
can tell (a) whether the permeability fields were drawn from the prior alone or conditioned
on boreholes, and (b) which value ``T_ref`` a difference ``T - T_ref`` refers to, and why.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

REFERENCES = ("mean", "median", "central")

_REFERENCE_TEXT = {
    "background": (
        "undisturbed groundwater temperature",
        "Measures the warming caused by the pumps. It is a fixed boundary value of the model and does not "
        "depend on the ensemble.",
    ),
    "mean": (
        "pixel-wise mean of the LGCNN outputs of all runs",
        "The inputs are draws from a distribution, so the centre of the output distribution is the natural "
        "reference. The mean minimises the mean squared deviation, and the RMS deviation from it is the "
        "ensemble SD.",
    ),
    "median": (
        "pixel-wise median of the LGCNN outputs of all runs",
        "The inputs are draws from a distribution, so the centre of the output distribution is the natural "
        "reference. The median minimises the mean absolute deviation and reacts less to a few very warm runs.",
    ),
    "central": (
        "LGCNN output on the central input field (cell-wise median permeability)",
        "Answers what a single run with the best-guess input would miss. LGCNN is nonlinear, so this output "
        "is not the mean or median of the outputs, and the central input is smoother than any realization.",
    ),
}


def input_origin(design: Mapping[str, Any] | None) -> dict[str, Any]:
    """How the input fields were generated, from the borehole design in ``meta.json``."""
    if not design:
        return dict(
            mode="unconditional",
            description="Every permeability field is an independent draw from the prior distribution. "
            "No reference field and no measurement enters.",
        )
    n = len(design["cells_rc"])
    if design.get("source") == "file":
        values = f"the {n} borehole values of {design['file']}"
    else:
        values = f"{n} synthetic boreholes read from one hidden field of the same prior (seed {design['truth_seed']})"
    return dict(
        mode="conditional",
        n_boreholes=n,
        borehole_source=design.get("source", "hidden field"),
        description="Every permeability field is an independent draw from the prior distribution, "
        f"conditioned on {values}. The fields are not perturbations of a reference field: "
        "only the borehole values are shared.",
    )


def declaration(meta: Mapping[str, Any], primary: str, *, has_central: bool, background: float) -> dict[str, Any]:
    """Input origin, reference values and their justification for ``meta`` and the chosen reference."""
    from ..sampling.prior import PermeabilityPrior

    if primary not in REFERENCES:
        raise ValueError(f"reference must be one of {', '.join(REFERENCES)}")
    if primary == "central" and not has_central:
        raise ValueError("the ensemble holds no LGCNN output on the central input field")
    names = ["background", "mean", "median"] + (["central"] if has_central else [])
    origin = input_origin(meta.get("boreholes"))
    not_used = "No single true field is used as the reference: "
    if origin["mode"] == "unconditional":
        not_used += "none exists, because the inputs come from the distribution alone."
    elif origin["borehole_source"] == "file":
        not_used += "the field between the boreholes is unknown."
    else:
        not_used += (
            "the hidden field behind the synthetic boreholes is one possible field, not the centre of the "
            "distribution, and would be unknown at a real site."
        )
    return dict(
        inputs=dict(prior=PermeabilityPrior.from_meta(meta).describe() if meta else "unknown (no meta.json)", **origin),
        primary_reference=primary,
        references={
            name: dict(definition=_REFERENCE_TEXT[name][0], justification=_REFERENCE_TEXT[name][1]) for name in names
        },
        background_C=background,
        not_used=not_used,
        note="Mean and median are computed from the same runs that are evaluated. This shrinks deviations by a "
        "factor of about sqrt(1 - 1/n), which is negligible for a few hundred runs.",
    )
