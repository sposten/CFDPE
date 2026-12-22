"""Richardson extrapolation and the Grid Convergence Index (Roache's GCI)."""
import math


def gci(fine, medium, coarse, r=2.0, safety=1.25):
    """Three solutions on grids refined by a constant ratio r."""
    e21, e32 = medium - fine, coarse - medium
    if e21 == 0 or e32 / e21 <= 0:
        raise ValueError("not converging monotonically; GCI does not apply")
    p = math.log(e32 / e21) / math.log(r)
    extrapolated = fine + (fine - medium) / (r**p - 1)
    g21 = safety * abs(e21 / fine) / (r**p - 1)
    g32 = safety * abs(e32 / medium) / (r**p - 1)
    return {"p": p, "extrapolated": extrapolated, "gci_fine": g21,
            "gci_medium": g32, "asymptotic": g32 / (r**p * g21)}


if __name__ == "__main__":
    # NASA's published tutorial case: inlet pressure recovery on three grids.
    for key, value in gci(0.97050, 0.96854, 0.96178).items():
        print(f"{key:13s} {value:.6f}")
