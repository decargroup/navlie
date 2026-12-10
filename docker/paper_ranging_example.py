"""
Reproduction of the "Example usage" section of the navlie paper (IROS 2023,
Sec. V, Figs. 6-8): SE(3) pose estimation (right perturbation) with a
body-frame-velocity input process model (eq. 7) and range measurements to
three anchors of known position (eq. 8, here the tag is at the body origin),
over 10 s, solved with EKF, IterEKF, UKF, CKF and Batch MAP.

The paper does not publish the exact script, noise levels, anchor positions or
seed, so these follow the repository's own SE(3) ranging examples
(examples/ex_ukf_se3.py, navlie.lib.datasets.SimulatedPoseRangingDataset):
Q = diag(0.01^2 I3, 0.1 I3), R = 0.1^2, P0 = diag(0.1^2 I3, 1 I3), inputs at
100 Hz, ranges at 10 Hz per anchor.

Outputs (in --out):
  paper_fig7_pos_error.png   norm of position error vs time, one trial  (paper Fig. 7)
  paper_fig8_nees.png        NEES vs time, one trial, expected NEES + 95% CI (paper Fig. 8)
  paper_mc_nees.png          Monte-Carlo average NEES with 95% CI (extra, --trials)
  paper_summary.json / .csv  numbers
"""
import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import navlie as nav
from navlie.lib import BodyFrameVelocity, RangePoseToAnchor, SE3State

T_END = 10.0
Q = np.diag([0.01**2, 0.01**2, 0.01**2, 0.1, 0.1, 0.1])
R = 0.1**2
P0 = np.diag([0.1**2, 0.1**2, 0.1**2, 1.0, 1.0, 1.0])
ANCHORS = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 2.0, 2.0]]
ESTIMATORS = ["EKF", "IterEKF", "UKF", "CKF", "Batch MAP"]


def input_profile(t, x):
    return np.array([np.sin(0.1 * t), np.cos(0.1 * t), np.sin(0.1 * t), 1, 0, 0])


def run_trial(seed, estimators=ESTIMATORS):
    np.random.seed(seed)
    process_model = BodyFrameVelocity(Q)
    meas_models = [RangePoseToAnchor(a, [0.0, 0.0, 0.0], R) for a in ANCHORS]
    dg = nav.DataGenerator(process_model, input_profile, Q, 100, meas_models, 10)
    x0_true = SE3State([0, 0, 0, 0, 0, 0], stamp=0.0, direction="right")
    state_true, input_data, meas_data = dg.generate(x0_true, 0, T_END, noise=True)
    x0 = x0_true.plus(nav.randvec(P0))  # initial estimate drawn from the prior

    out, timing = {}, {}
    for name in estimators:
        t0 = time.time()
        if name == "Batch MAP":
            est = nav.BatchEstimator(solver_type="GN", max_iters=30, verbose=False)
            estimates = est.solve(x0.copy(), P0, input_data, meas_data, process_model)
        else:
            kf = {
                "EKF": lambda: nav.ExtendedKalmanFilter(process_model),
                "IterEKF": lambda: nav.IteratedKalmanFilter(process_model),
                "UKF": lambda: nav.UnscentedKalmanFilter(process_model, iterate_mean=False),
                "CKF": lambda: nav.CubatureKalmanFilter(process_model, iterate_mean=False),
            }[name]()
            estimates = nav.run_filter(kf, x0.copy(), P0, list(input_data), list(meas_data),
                                       disable_progress_bar=True)
        timing[name] = time.time() - t0
        out[name] = nav.GaussianResultList.from_estimates(estimates, state_true)
    return out, timing


def pos_err(res):
    return np.linalg.norm(res.value[:, :3, 3] - res.value_true[:, :3, 3], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {"setup": {"T_end": T_END, "anchors": ANCHORS, "R": R,
                         "Q_diag": np.diag(Q).tolist(), "P0_diag": np.diag(P0).tolist()}}

    # ---------------- single trial: paper Figs. 7 and 8 ----------------
    res, timing = run_trial(args.seed)
    fig7, ax7 = plt.subplots(figsize=(6, 3))
    fig8, ax8 = plt.subplots(figsize=(6, 3))
    rows = []
    for i, name in enumerate(ESTIMATORS):
        r = res[name]
        e = pos_err(r)
        ax7.plot(r.stamp, e, label=name, color=f"C{i}")
        ax8.plot(r.stamp, r.nees, label=name, color=f"C{i}")
        late = r.stamp >= 5.0
        row = dict(estimator=name, pos_err_t0=float(e[0]), pos_err_final=float(e[-1]),
                   pos_rmse_5_10s=float(np.sqrt(np.mean(e[late] ** 2))),
                   mean_nees=float(np.mean(r.nees)), mean_nees_5_10s=float(np.mean(r.nees[late])),
                   frac_nees_in_95ci=float(np.mean((r.nees >= r.nees_lower_bound(0.95)) &
                                                   (r.nees <= r.nees_upper_bound(0.95)))),
                   runtime_s=timing[name])
        rows.append(row)
    r = res["EKF"]
    ax8.plot(r.stamp, r.dof, "k--", label="Expected NEES")
    ax8.plot(r.stamp, r.nees_lower_bound(0.95), "k:", label="95% CI")
    ax8.plot(r.stamp, r.nees_upper_bound(0.95), "k:")
    ax7.set(xlabel="Time [s]", ylabel="Norm of Pos. Error [m]"); ax7.legend()
    ax8.set(xlabel="Time [s]", ylabel="NEES"); ax8.legend(fontsize=7)
    fig7.tight_layout(); fig8.tight_layout()
    fig7.savefig(os.path.join(args.out, "paper_fig7_pos_error.png"), dpi=120)
    fig8.savefig(os.path.join(args.out, "paper_fig8_nees.png"), dpi=120)
    summary["single_trial"] = rows

    print(f"[paper] single trial (seed {args.seed}), 3 anchors, {T_END:.0f} s, dof 6 (expected NEES 6)")
    print(f"[paper] {'estimator':10s} {'|e_p|(0)':>9s} {'|e_p|(T)':>9s} {'RMSE5-10':>9s} "
          f"{'meanNEES':>9s} {'NEES5-10':>9s} {'in95CI':>7s} {'time[s]':>8s}")
    for w in rows:
        print(f"[paper] {w['estimator']:10s} {w['pos_err_t0']:9.3f} {w['pos_err_final']:9.3f} "
              f"{w['pos_rmse_5_10s']:9.3f} {w['mean_nees']:9.2f} {w['mean_nees_5_10s']:9.2f} "
              f"{w['frac_nees_in_95ci']:7.2f} {w['runtime_s']:8.2f}")

    # ---------------- Monte Carlo (extra, filters only) ----------------
    mc_rows = []
    if args.trials > 0:
        filters = ["EKF", "IterEKF", "UKF", "CKF"]
        trials = [run_trial(1000 + k, filters)[0] for k in range(args.trials)]
        fig, ax = plt.subplots(figsize=(6, 3))
        for i, name in enumerate(filters):
            mc = nav.MonteCarloResult([t[name] for t in trials])
            ax.plot(mc.stamp, mc.average_nees, label=name, color=f"C{i}")
            lo, hi = mc.nees_lower_bound(0.95), mc.nees_upper_bound(0.95)
            frac = float(np.mean((mc.average_nees >= lo) & (mc.average_nees <= hi)))
            rmse = np.sqrt(np.mean([pos_err(t[name]) ** 2 for t in trials], axis=0))
            late = mc.stamp >= 5.0
            mc_rows.append(dict(estimator=name, trials=args.trials,
                                avg_nees=float(np.mean(mc.average_nees)),
                                avg_nees_5_10s=float(np.mean(mc.average_nees[late])),
                                frac_avg_nees_in_95ci=frac,
                                pos_rmse_5_10s=float(np.sqrt(np.mean(rmse[late] ** 2)))))
        ax.plot(mc.stamp, mc.expected_nees, "k--", label="Expected NEES")
        ax.plot(mc.stamp, lo, "k:", label="95% CI"); ax.plot(mc.stamp, hi, "k:")
        ax.set(xlabel="Time [s]", ylabel=f"Avg. NEES ({args.trials} trials)"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "paper_mc_nees.png"), dpi=120)
        print(f"[paper] Monte Carlo: {args.trials} trials, average NEES (expected 6)")
        for w in mc_rows:
            print(f"[paper] MC {w['estimator']:8s} avgNEES={w['avg_nees']:6.2f} avgNEES(5-10s)="
                  f"{w['avg_nees_5_10s']:6.2f} in95CI={w['frac_avg_nees_in_95ci']:.2f} "
                  f"posRMSE(5-10s)={w['pos_rmse_5_10s']:.3f} m")
    summary["monte_carlo"] = mc_rows

    with open(os.path.join(args.out, "paper_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "paper_summary.csv"), "w") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for w in rows:
            f.write(",".join(str(v) for v in w.values()) + "\n")

    # Qualitative checks against the paper: all estimators converge from the
    # ~1 m initial error to small position error, NEES of order dof (Fig. 8 y-range 0-40).
    ok = all(w["pos_err_final"] < 0.3 and w["mean_nees_5_10s"] < 40 for w in rows)
    print(f"[paper] CHECK {'PASS' if ok else 'FAIL'}: final pos. error "
          f"{min(w['pos_err_final'] for w in rows):.3f}-{max(w['pos_err_final'] for w in rows):.3f} m, "
          f"mean NEES(5-10 s) {min(w['mean_nees_5_10s'] for w in rows):.1f}-"
          f"{max(w['mean_nees_5_10s'] for w in rows):.1f} (dof 6)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
