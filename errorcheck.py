import numpy as np
import pickle
import time
from Const import Const
from ComputeTransitionProbabilities import compute_transition_probabilities
from ComputeExpectedStageCosts import compute_expected_stage_cost
from Solver import solution


# --- Select which matrix to test ---
# Options: "P" (transition probabilities), "Q" (expected stage costs), "J" (optimal costs/policy)
MODE = "J"
no = 4  #test number
printing = 0

C = Const()

if no != 4:
    # --- Load test configuration ---
    with open(f"tests/test{no}.pkl", "rb") as f:
        overrides = pickle.load(f)

    for k, v in overrides.items():
        setattr(C, k, v)

    # --- Load gold reference data ---
    gold = np.load(f"tests/test{no}.npz")

# --- Compute your version ---
print(f"\n🧮 Running in mode: {MODE}")
print(f"Frame dimensions: {C.X} x {C.Y}")
print(f"Max/Min velocity: {C.V_max}")
print(f"Max/Min velocity variance: {C.V_dev}")
print(f"Gain normal: {C.U_weak}")
print(f"Gain strong: {C.U_strong}")
print(f"Avaliable heights: {C.S_h}")
print(f"Gap Dimension: {C.G}")
print(f"Dmin: {C.D_min}")
print(f"State space size: {C.K}")
print(F"Input costs, strong: {C.lam_strong}, weak: {C.lam_weak}\n")

if MODE == "P":
    t0 = time.time()
    mine = compute_transition_probabilities(C)
    elapsed = time.time() - t0
    if no != 4:
        ref = gold["P"]
elif MODE == "Q":
    t0 = time.time()
    mine = compute_expected_stage_cost(C)
    elapsed = time.time() - t0
    if no != 4:
        ref = gold["Q"]
elif MODE == "J":
    t0 = time.time()
    J_opt, u_opt = solution(C)   ##here
    elapsed = time.time() - t0
    if no != 4:
        ref_J = gold["J"]
        ref_u = gold["u"] if "u" in gold.files else None
else:
    raise ValueError(f"Unsupported mode: {MODE}")

# --- Comparison parameters ---
RTOL = 1e-4
ATOL = 1e-7
print(f"\n⏱️ Time elapsed: {elapsed:.6f} seconds")

if no != 4:
    state_space = C.state_space
    input_space = C.input_space
    # --- Comparison logic ---
    if MODE in ("P", "Q"):
        delta = np.abs(mine - ref)
        diff_indices = np.where(~np.isclose(mine, ref, rtol=RTOL, atol=ATOL))

        if len(diff_indices[0]) == 0:
            print("✅ All values match within tolerance!")
        else:
            N = 10
            print(f"⚠️ {len(diff_indices[0])} differences found, showing the biggest {N}:")
            sorted_indices = np.argsort(delta[diff_indices])[::-1][:N]

            if MODE == "P":
                for idx in sorted_indices:
                    i, j, l = diff_indices[0][idx], diff_indices[1][idx], diff_indices[2][idx]
                    print(f"State {state_space[i]} -> Next state {state_space[j]} with input {input_space[l]}: "
                        f"Yours = {mine[i,j,l]:.6f}, Ref = {ref[i,j,l]:.6f}, Δ = {delta[i,j,l]:.6f}, "
                        f"indices: {i,j,l}")
            else:  # MODE == "Q"
                for idx in sorted_indices:
                    i, l = diff_indices[0][idx], diff_indices[1][idx]
                    print(f"State {state_space[i]} with input {input_space[l]}: "
                        f"Yours = {mine[i,l]:.6f}, Ref = {ref[i,l]:.6f}, Δ = {delta[i,l]:.6f}, "
                        f"indices: {i,l}")

    elif MODE == "J":
        # --- Compare optimal cost ---
        if not np.allclose(J_opt, ref_J, rtol=RTOL, atol=ATOL):
            print("❌ Wrong optimal cost (J differs)")
            delta = np.abs(J_opt - ref_J)
            diff_indices = np.where(~np.isclose(J_opt, ref_J, rtol=RTOL, atol=ATOL))
            N = min(10, len(diff_indices[0]))
            sorted_indices = np.argsort(delta[diff_indices])[::-1][:N]
            print(f"⚠️ {len(diff_indices[0])} differences found, showing {N} largest:")

            for idx in sorted_indices:
                i = diff_indices[0][idx]
                j_mine, j_ref, j_delta = J_opt[i], ref_J[i], delta[i]
                if ref_u is not None:
                    u_mine, u_ref = u_opt[i], ref_u[i]
                    print(f"State {state_space[i]}: J(yours)={j_mine:.6f}, J(ref)={j_ref:.6f}, ΔJ={j_delta:.6f}, "
                        f"u(yours)={u_mine}, u(ref)={u_ref}, index={i}")
                else:
                    print(f"State {state_space[i]}: J(yours)={j_mine:.6f}, J(ref)={j_ref:.6f}, ΔJ={j_delta:.6f}, index={i}")
        else:
            print("✅ Correct optimal cost")

        # --- Compare optimal policy if available ---
        if ref_u is not None:
            if not np.array_equal(u_opt, ref_u):
                print("\n⚠️ Policy differs from golden (may be OK if ties exist)")
                mismatches = np.where(u_opt != ref_u)[0]
                N = min(10, len(mismatches))
                print(f"First {N} differing policies:")

                # Compute Q and P once for expected-cost comparisons
                P = compute_transition_probabilities(C)
                Q = compute_expected_stage_cost(C)

                eq = 0

                for i in mismatches[:N]:
                    u_ref_val = ref_u[i]                     # the action value from golden
                    u_ref_idx = np.where(input_space == u_ref_val)[0][0]  # get its index in input_space

                    # Your expected cost if you take the *reference* action
                    J_yours_with_ref = Q[i, u_ref_idx] + np.dot(P[i, :, u_ref_idx], J_opt)

                    # Check if this is significantly different from your computed J
                    if not np.isclose(J_yours_with_ref, J_opt[i], rtol=1e-4, atol=1e-7):
                        print(
                            f"State {state_space[i]}:\n"
                            f"  u(yours)={u_opt}, u(ref)={ref_u[i]} (index {u_ref_idx})\n"
                            f"  J(yours)={J_opt[i]:.6f}, J(ref)={ref_J[i]:.6f}\n"
                            f"  J(yours|ref_action)={J_yours_with_ref:.6f} "
                            f"(expected cost if you used reference action)"
                        )
                    else:
                        # Optional: skip printing since the expected cost is essentially the same
                        eq += 1
                
                if eq == len(mismatches):
                    print("\n✅ Policies are exacly equivalent")
            else:
                print("\n✅ Policy matches golden")