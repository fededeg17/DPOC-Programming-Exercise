"""Solver.py

Template to solve the stochastic shortest path problem.

Dynamic Programming and Optimal Control
Fall 2025
Programming Exercise

Contact: Antonio Terpin aterpin@ethz.ch

Authors: Marius Baumann, Antonio Terpin

--
ETH Zurich
Institute for Dynamic Systems and Control
--
"""

import numpy as np
from Const import Const
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse import identity
from scipy.sparse import vstack
from scipy.sparse.linalg import bicgstab

def solution(C: Const) -> tuple[np.array, np.array]:
    """Computes the optimal cost and the optimal control policy. 
    
    You can solv2ve the SSP by any method:
    - Value Iteration
    - Policy Iteration
    - Linear Programming
    - A combination of the above
    - Others?

    Args:
        C (Const): The constants describing the problem instance.

    Returns:
        np.array: The optimal cost to go for the stochastic SPP, 
            of shape (C.K,), where C.K is the number of states.
        np.array: The optimal control policy for the stochastic SPP, 
            of shape (C.K,), where each entry is in {0,...,C.L-1}.
    """
    
    # You're free to use the functions below, implemented in the previous
    # tasks, or come up with something else.
    # If you use them, you need to add the corresponding imports 
    # at the top of this file.
    # P = compute_transition_probabilities(C)
    # Q = compute_expected_stage_cost(C)
    
    # TODO: implement Value Iteration, Policy Iteration, Linear Programming 
    # or a combination of these

    L = 3
    K = C.K
    J_opt = np.full(K, -1.0, dtype=np.float32)
    J_opt_n = J_opt
    q_pi = J_opt
    u_opt = np.empty(K, dtype=np.int8)     # allocate once
    m = np.empty(K, dtype=np.float32) # temp for minimum
    u_prev = u_opt
    data_dtype = np.float32

    rows = [np.empty(0, dtype=np.int32) for _ in range(3)]
    cols = [np.empty(0, dtype=np.int32) for _ in range(3)]
    vals = [np.empty(0, dtype=np.float32) for _ in range(3)]
    pdtyp = np.int8
    state_space = np.array(C.state_space).astype(pdtyp)

    def append_block_from_arrays_fast(src_idx, dest_idx, actions_arr, prob_arr, rows, cols, vals):
        for a in (0,1,2):
            mask = (actions_arr == a)
            rows[a] = np.concatenate([rows[a], src_idx[mask]])
            cols[a] = np.concatenate([cols[a], dest_idx[mask]])
            vals[a] = np.concatenate([vals[a], prob_arr[mask]])

    M = C.M
    heights = C.S_h
    h0 = heights[0]
    dmin = C.D_min
    X = C.X
    Y = C.Y
    g = C.g
    gap = C.G
    
    def shift_obstacles_no_reuse(s_in):
        s_in[:, 2+M : 2+2*M-1] = s_in[:, 3+M : 2+2*M]  # h shift
        s_in[:, 2 + 2 * M - 1] = h0            #last h is always S_h[0]
        s_in[:, 2:2 + M - 1] = s_in[:, 3:2 + M]  # d shift
        s_in[:, 2 + M - 1] = 0
        return s_in
        
    def make_transitions(indices, i):
        rows_per_index = v_scenarios - m_list[indices] + 1  # length = len(indices)
        total_rows = np.sum(rows_per_index) * height_scenarios
        i_states_all = np.empty(total_rows, dtype=np.int32)
        actions_all  = np.empty(total_rows, dtype=np.int8)
        j_states_all  = np.empty((total_rows, 2*M + 2), dtype=ss_mod.dtype)
        probs_all    = np.empty(total_rows, dtype=np.float32)
        offset = 0
        for m in range(1, 2*v_dev_max + 2, 1):
            #check not empty
            indices_f = indices[m_mask[m][indices]]
            # Base state copy
            N = len(indices_f)
            if N == 0:
                continue
            base = ss_mod[indices_f]
            rep = (v_scenarios - m + 1)

            # Expand for velocity scenarios
            j_states = np.tile(base, (rep, 1))

            # Action pattern (same for both Sd, Sp)
            actions = np.hstack([
                np.full(N, 0),
                np.full(N, 1),
                np.full((rep - 2) * N, 2),
            ])
            actions = np.tile(actions, height_scenarios)

            # Velocity distributions
            probs_actions = np.hstack([
                np.full(2*N, 1),
                np.full((rep - 3) * N, 1/(2*v_dev_max + 1)),
                np.full(N, m/(2*v_dev_max + 1)),
            ])

            probs_actions = np.tile(probs_actions, height_scenarios)

            # Insert vo / vw / vs velocity values
            j_states[0:N, 1] = vo[indices_f] + V_max
            j_states[N:2*N, 1] = vw[indices_f] + V_max
            if rep == 3:
                j_states[2*N:3*N, 1] = 2*V_max
            else:
                for dev in range(rep - 2):
                    start = (2 + dev) * N
                    end   = (3 + dev) * N
                    j_states[start:end, 1] = vsbase[indices_f] + V_dev[dev] + V_max

            # Tile again for heights
            j_states = np.tile(j_states, (height_scenarios, 1))

            # Height offsets
            heights_block = np.hstack([
                np.full(2*(rep)*N, 0),
                *[np.full((rep)*N, h - h0) for h in heights[1:]]
            ])

            # s_free values
            s_free_block = np.hstack([
                np.full((rep)*N, 0),
                np.tile(s_free[indices_f] + 1, (rep)*(height_scenarios - 1))
            ])

            # Insert into state vectors
            j_states[:, 3+i]      = s_free_block
            j_states[:, 3+i+M]    = heights_block

            # Spawn probabilities
            spawn_vec = spawn_prob[indices_f]
            spawn_expanded = np.hstack([
                np.tile(1 - spawn_vec, (rep)),
                np.tile(spawn_vec, (rep)*(height_scenarios - 1)) / (height_scenarios - 1)
            ])

            probs = spawn_expanded * probs_actions

            nrows_chunk = N * (rep) * height_scenarios
            i_states_all[offset:offset+nrows_chunk] = np.tile(indices_f, (rep) * height_scenarios)
            actions_all[offset:offset+nrows_chunk] = actions
            j_states_all[offset:offset+nrows_chunk, :] = j_states
            probs_all[offset:offset+nrows_chunk] = probs

            offset += nrows_chunk

        return i_states_all, actions_all, j_states_all, probs_all
    
    def make_transitions_s_cert(indices, i):
        rows_per_index = v_scenarios - m_list[indices] + 1  # length = len(indices)
        total_rows = np.sum(rows_per_index) * (height_scenarios - 1)
        # preallocate
        i_states_all = np.empty(total_rows, dtype=np.int32)
        actions_all  = np.empty(total_rows, dtype=np.int8)
        j_states_all  = np.empty((total_rows, 2*M + 2), dtype=ss_mod.dtype)
        probs_all    = np.empty(total_rows, dtype=np.float32)
        offset = 0
        for m in range(1, 2*v_dev_max + 2, 1):
            #check not empty
            indices_f = indices[m_mask[m][indices]]
            # Base state copy
            N = len(indices_f)
            if N == 0:
                continue
            base = ss_mod[indices_f]
            rep = (v_scenarios - m + 1)
            # Common core logic for both Sd and Sp

            # Expand for velocity scenarios
            j_states = np.tile(base, (rep, 1))

            # Action pattern (same for both Sd, Sp)
            actions = np.hstack([
                np.full(N, 0),
                np.full(N, 1),
                np.full((rep - 2) * N, 2),
            ])
            actions = np.tile(actions, height_scenarios - 1)

            # Velocity distributions
            probs_actions = np.hstack([
                np.full(2*N, 1),
                np.full((rep - 3) * N, 1/(2*v_dev_max + 1)),
                np.full(N, m/(2*v_dev_max + 1)),
            ])

            probs_actions = np.tile(probs_actions, height_scenarios - 1)

            # Insert vo / vw / vs velocity values
            j_states[0:N, 1] = vo[indices_f] + V_max
            j_states[N:2*N, 1] = vw[indices_f] + V_max
            if rep == 3:
                j_states[2*N:3*N, 1] = 2*V_max
            else:
                for dev in range(rep - 2):
                    start = (2 + dev) * N
                    end   = (3 + dev) * N
                    j_states[start:end, 1] = vsbase[indices_f] + V_dev[dev] + V_max

            # Tile again for heights
            j_states = np.tile(j_states, (height_scenarios - 1, 1))

            # Height offsets
            heights_block = np.hstack([
                np.full((rep)*N, 0),
                *[np.full((rep)*N, h - h0) for h in heights[1:]]
            ])

            # s_free values
            s_free_block = np.full(N * rep * (height_scenarios - 1), X-1)

            # Insert into state vectors
            j_states[:, 3+i]      = s_free_block
            j_states[:, 3+i+M]    = heights_block

            # Spawn probabilities
            spawn_expanded = np.full(N * rep * (height_scenarios - 1), 1 / (height_scenarios - 1))

            probs = spawn_expanded * probs_actions

            nrows_chunk = N * (rep) * (height_scenarios - 1)
            i_states_all[offset:offset+nrows_chunk] = np.tile(indices_f, (rep) * (height_scenarios - 1))
            actions_all[offset:offset+nrows_chunk] = actions
            j_states_all[offset:offset+nrows_chunk, :] = j_states
            probs_all[offset:offset+nrows_chunk] = probs

            offset += nrows_chunk

        return i_states_all, actions_all, j_states_all, probs_all
    
    height_scenarios = len(heights) + 1

    # Make a working copy
    ss = np.empty((K,2+2*M), dtype= pdtyp)
    ss[:,:] = state_space[:,:]

    # Shift each dimension so minimum value is zero
    V_max = C.V_max
    ss[:,1] += V_max
    ss[:,2+M:] -= h0

    # Compute dims using shifted values
    dims = ss.max(axis=0) + 1
    
    # Now ravel_multi_index is guaranteed valid
    linear_state_idx = np.ravel_multi_index(ss.T, dims)

    # flat lookup array over bounding box (initialized to -1 for invalid states)
    grid_size = int(np.prod(dims))
    lookup_flat = -np.ones(grid_size, dtype=np.int32)

    # linear indices of all valid states
    lookup_flat[linear_state_idx] = np.arange(K, dtype=np.int32)

    # helper to convert an (N, D) array of states -> (N,) state indices (or -1 if invalid)
    def states_to_idx(dest_states, source_indices=None):
        """
        dest_states: ndarray shape (N, D) with integer components
        returns: ndarray shape (N,) int32 with state indices (or -1 for states outside bounding box
                or not present in the enumeration)
        """
        lin = np.ravel_multi_index(dest_states.T, dims)
        idx = lookup_flat[lin]
        return idx

    # === STEP 1: PRECOMPUTE STATE FEATURES ===
    # Features: passing (d1 == 0), can_spawn (based on dsum), terminal (collision)
    dk1 = state_space[:, 2]
    dsum = np.sum(state_space[:, 2:2 + M], axis=1)
    s_free = X - 1 - dsum                                 #this contains all the free space for each i state space, very useful
    #vnexts
    spawn_prob = (s_free - dmin + 2) / (X - dmin)
    can_spawn = s_free >= dmin - 1

    passing = dk1 == 0
    spawn_cert = dk1 == 1

    ybird = state_space[:, 0]
    h1 = state_space[:, 2 + M]
    delta = np.abs(ybird - h1)
    terminal = np.zeros_like(passing, dtype=bool)
    terminal[passing] = delta[passing] > (gap - 1) / 2

    v_dev_max = C.V_dev
    u_s = C.U_strong
    u_w = C.U_weak
    u_o = C.U_no_flap
    
    v = state_space[:,1]
    V_dev = np.arange(-v_dev_max, v_dev_max + 1)
    vo = np.clip(v + u_o - g, -V_max, V_max)
    vw = np.clip(v + u_w - g, -V_max, V_max)
    vsbase = v + u_s - g
    vref = np.asarray(np.maximum(V_max, vsbase - v_dev_max), dtype=np.int8)
    m_list = np.asarray(np.maximum(1, vsbase + v_dev_max - vref + 1), dtype=np.int8)
    # total number of states
    m_mask = [None] * (2* v_dev_max + 2)
    for i in range(1, 2* v_dev_max + 2, 1):
        m_mask[i] = m_list == i

    def generate_d_zero_masks(state_space):
        d_tail = state_space[:, 2+1 : 2+M]     # d2..dM 
        zeros = (d_tail == 0)

        first_zero_masks = []
        for k in range(M - 1):
            before = ~zeros[:, :k].any(axis=1)
            at = zeros[:, k]
            first_zero_masks.append(before & at)

        no_zero_mask = ~(zeros.any(axis=1))

        # Append as the final mask
        first_zero_masks.append(no_zero_mask)

        return first_zero_masks
    
    first_zero_masks = generate_d_zero_masks(state_space)
    idx_pass  = np.nonzero(passing & ~terminal)[0]
    idx_npass = np.nonzero(~passing)[0]

    ss_mod = np.empty_like(state_space)

    # write back into original index positions
    ss_mod[idx_pass]  = shift_obstacles_no_reuse(state_space[idx_pass])
    ss_mod[idx_npass] = state_space[idx_npass]
    ss_mod[:,0] = np.clip(ss_mod[:, :2].sum(axis=1), 0, Y-1)
    ss_mod[:,2] -= 1
    ss_mod[:,2+M:] -= h0

    idx_base = np.nonzero(~terminal)[0]
    indices_maxs = idx_base[~can_spawn[idx_base]]
    indices_maxS = idx_base[can_spawn[idx_base]]
    idx_drift = indices_maxS[~passing[indices_maxS]]
    idx_pass = indices_maxS[passing[indices_maxS]]
    v_scenarios = 2 + 2*v_dev_max + 1

    # drifting or passing with m-loop expansion
    rows_per_index = v_scenarios - m_list[indices_maxs] + 1  # len(indices)
    total_rows = int(np.sum(rows_per_index))
    i_states_all = np.empty(total_rows, dtype=np.int32)
    actions_all  = np.empty(total_rows, dtype=np.int8)
    j_states_all = np.empty((total_rows, 2*M + 2), dtype=ss_mod.dtype)
    probs_all    = np.empty(total_rows, dtype=np.float32)

    offset = 0
    for m in range(1, 2* v_dev_max + 2, 1):
        indices_f = indices_maxs[m_mask[m][indices_maxs]]
        N = len(indices_f)
        if N == 0:
            continue
        rep = (v_scenarios - m + 1)
        # Base state copy
        base = ss_mod[indices_f].copy()

        # Expand for velocity scenarios
        j_states = np.tile(base, (rep, 1))

        # Actions
        actions_block = np.hstack([
            np.full(N, 0),
            np.full(N, 1),
            np.full((rep - 2) * N, 2)
        ])

        # Probabilities
        probs_block = np.hstack([
            np.full(2*N, 1),
            np.full((rep - 3) * N, 1/(2*v_dev_max + 1)),
            np.full(N, m/(2*v_dev_max + 1)),
        ])

        # Insert velocities
        j_states[0:N, 1] = vo[indices_f] + V_max
        j_states[N:2*N, 1] = vw[indices_f] + V_max
        if rep == 3:
            j_states[2*N:3*N, 1] = 2*V_max
        else:
            for dev in range(rep - 2):
                start = (2 + dev) * N
                end   = (3 + dev) * N
                j_states[start:end, 1] = vsbase[indices_f] + V_dev[dev] + V_max
        
        # Fill preallocated arrays
        nrows_chunk = N * rep
        i_states_all[offset:offset+nrows_chunk] = np.tile(indices_f, rep)
        j_states_all[offset:offset+nrows_chunk, :] = j_states
        actions_all[offset:offset+nrows_chunk] = actions_block
        probs_all[offset:offset+nrows_chunk] = probs_block

        offset += nrows_chunk
    
    indices_maxS_it = [None] * (M - 2)
    i_states_maxS_it = [None] * (M - 2)
    actions_S_it = [None] * (M - 2)
    j_states_maxS_it = [None] * (M - 2)
    probs_S_it = [None] * (M - 2)
    # intersect boolean masks with idx arrays
    mask_drift = first_zero_masks[0]
    mask_pass  = first_zero_masks[1]

    # pick only relevant indices
    ids_drift_c = idx_drift[mask_drift[idx_drift] & spawn_cert[idx_drift]]
    ids_drift = idx_drift[mask_drift[idx_drift] & ~spawn_cert[idx_drift]]
    ids_pass  = idx_pass[mask_pass[idx_pass]]
    indices_maxS_it = np.concatenate([ids_drift, ids_pass])  
            
    i_states_maxS_itd, actions_S_itd, j_states_maxS_itd, probs_S_itd = \
        make_transitions_s_cert(ids_drift_c, 0)
    i_states_maxS_itp, actions_S_itp, j_states_maxS_itp, probs_S_itp = \
        make_transitions(indices_maxS_it, 0)
    
    for i in range(M - 2):
        # intersect boolean masks with idx arrays
        mask_drift = first_zero_masks[i+1]
        mask_pass  = first_zero_masks[i+2]

        # pick only relevant indices
        ids_drift = idx_drift[mask_drift[idx_drift]]
        ids_pass  = idx_pass[mask_pass[idx_pass]]

        indices_maxS_it[i] = np.concatenate([ids_drift, ids_pass])                       
        i_states_maxS_it[i], actions_S_it[i], j_states_maxS_it[i], probs_S_it[i] = \
            make_transitions(indices_maxS_it[i], i+1)
        
    src_idx_maxS = np.hstack([
        i_states_all,
        i_states_maxS_itd,
        i_states_maxS_itp,
        *[i_states_maxS_it[i] for i in range(M-2)],
    ])

    actions_maxS = np.hstack([
        actions_all,
        actions_S_itd,
        actions_S_itp,
        *[actions_S_it[i] for i in range(M - 2)],
    ])

    dest_states_maxS = np.concatenate([
        j_states_all,
        j_states_maxS_itd,
        j_states_maxS_itp,
        *[j_states_maxS_it[i] for i in range(M - 2)],
    ], axis=0)

    spawn_prob_maxS = np.hstack([
        probs_all,
        probs_S_itd,
        probs_S_itp,
        *[probs_S_it[i] for i in range(M - 2)],
    ])

    dest_idx_maxS = states_to_idx(dest_states_maxS, src_idx_maxS)

    append_block_from_arrays_fast(src_idx_maxS, dest_idx_maxS, actions_maxS, spawn_prob_maxS, rows, cols, vals)

    def build_csr_from_triplets(rows_list, cols_list, vals_list, K, dtype=data_dtype):
        mats = []
        for a in (0,1,2):
            r = np.asarray(rows_list[a], dtype=np.int32)
            c = np.asarray(cols_list[a], dtype=np.int32)
            v = np.asarray(vals_list[a], dtype=dtype)
            # directly build CSR (assumes no duplicates)
            mats.append(csr_matrix((v, (r, c)), shape=(K, K), dtype=dtype))
        return mats

    P0, P1, P2 = build_csr_from_triplets(rows, cols, vals, K)
    P_big = vstack((P0, P1, P2))

    tol = 5e-5
    lintol = 1e-4
    max_iter = 100

    # Preallocate everything
    I_sparse = identity(K, format="csr", dtype=np.int8)
    lw = np.float16(C.lam_weak)
    ls = np.float16(C.lam_strong)
    Q = np.full((K, L), -1.0, dtype=np.float16)
    Q[:,1] += lw
    Q[:,2] += ls
    wc = lw -1
    sc = ls - 1
    base_indices = np.arange(K, dtype=np.int32)
    if K < 1000:
        stalltotf = 2
        stalltot = 2
        stallinc = 1
    else:
        stalltotf = round(3*K / 1000)
        stalltot = max(round(stalltotf/3),2)
        stallinc = stalltot

    counter = 0
    countcheck = max(1, int(0.0005 * K))
    pct = 0
    pct0 = 0

    while True:
        c0 = P0.dot(J_opt) - 1
        c1 = P1.dot(J_opt) + wc
        c2 = P2.dot(J_opt) + sc
        m = c0
        u_opt[:] = 0
        mask = c1 < m
        u_opt[mask] = 1
        m[mask] = c1[mask]
        mask = c2 < m
        u_opt[mask] = 2
        m[mask] = c2[mask]
        pct = np.count_nonzero(u_opt != u_prev)
        u_prev = u_opt
        J_opt = m
        counter += 1 if pct <= countcheck else 0

        if counter >= stalltotf:
            counter = 0
            q_pi = Q[base_indices, u_opt]
            P_pi = P_big[u_opt.astype(np.int64) * K + base_indices, :]
            J_opt, info = bicgstab(I_sparse - P_pi, q_pi, x0=J_opt, atol=lintol, maxiter=100)
            break

    for it in range(max_iter):
        c0 = P0.dot(J_opt) - 1
        c1 = P1.dot(J_opt) + wc
        c2 = P2.dot(J_opt) + sc
        m = c0
        u_opt[:] = 0
        mask = c1 < m
        u_opt[mask] = 1
        m[mask] = c1[mask]
        mask = c2 < m
        u_opt[mask] = 2
        m[mask] = c2[mask]
        pct = np.count_nonzero(u_opt != u_prev)
        u_prev = u_opt
        
        pct0 += 1 if pct == 0 else 0
        counter += 1 if pct <= countcheck else 0
        
        if pct0 >= 3:
            J_opt_n = m
            if np.max(np.abs(J_opt_n - J_opt)) < tol:
                break
            J_opt = J_opt_n
        else:
            J_opt = m
    
        if counter >= stalltot:
            stalltot += stallinc
            counter = 0
            q_pi = Q[base_indices, u_opt]
            P_pi = P_big[u_opt.astype(np.int64) * K + base_indices, :]
            J_opt, info = bicgstab(I_sparse - P_pi, q_pi, x0=J_opt, atol=lintol, maxiter=100)
                  
    input_space = np.array([u_o, u_w, u_s]).astype(np.int8)
    u_opt = input_space[u_opt]

    return J_opt_n, u_opt