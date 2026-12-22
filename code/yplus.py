"""First-cell height for a target y+, from a flat-plate skin-friction estimate."""
import math


def first_cell(speed, length, nu, y_plus, growth=1.2):
    re_x = speed * length / nu
    cf = 0.026 / re_x ** (1 / 7)             # turbulent flat plate, local
    u_tau = speed * math.sqrt(cf / 2)        # tau_w = cf * rho U^2 / 2
    y = y_plus * nu / u_tau                  # distance from wall to the first point
    delta = 0.37 * length / re_x ** 0.2      # boundary-layer thickness
    first = 2 * y                            # cell height if values live at centers
    layers = math.log(1 + delta * (growth - 1) / first) / math.log(growth)
    return re_x, cf, u_tau, y, delta, math.ceil(layers)


if __name__ == "__main__":
    print("Air at 20 C, nu = 1.51e-5 m^2/s, U = 30 m/s, x = 1 m, growth 1.2")
    for target in (1, 50):
        re, cf, ut, y, d, k = first_cell(30, 1.0, 1.51e-5, target)
        print(f"y+={target:3d}: Re_x={re:.3g} cf={cf:.5f} u_tau={ut:.3f} m/s "
              f"y={y*1e6:.1f} um  cell height={2*y*1e6:.1f} um  "
              f"delta={d*1e3:.1f} mm  layers={k}")
