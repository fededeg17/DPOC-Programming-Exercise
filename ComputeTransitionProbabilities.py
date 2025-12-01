"""ComputeTransitionProbabilities.py

Template to compute the transition probability matrix.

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

def compute_transition_probabilities(C:Const) -> np.array:
    """Computes the transition probability matrix P.

    Args:
        C (Const): The constants describing the problem instance.

    Returns:
        np.array: Transition probability matrix of shape (K,K,L), where:
            - K is the size of the state space;
            - L is the size of the input space.
            - P[i,j,l] corresponds to the probability of transitioning
              from the state i to the state j when input l is applied.
    """
    P = np.zeros((C.K, C.K, C.L))

    # TODO fill the transition probability matrix P here
    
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
    
    def build_state_dtype(M):
        return np.dtype([
            ('y','i4'),
            ('v','i4'),
            ('d','i4', M),
            ('h','i4', M),
        ])

    state_space = np.array(C.state_space).astype(np.int32)
    height_scenarios = len(heights) + 1

    # Build dtype + structured view
    dtype = build_state_dtype(M)
    structured_states = state_space.view(dtype).reshape(-1)

    # Build dictionary
    state_to_idx = {s.tobytes(): i for i,s in enumerate(structured_states)}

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

    delta = np.abs(state_space[:, 0] - state_space[:, 2 + M])
    terminal = delta > (gap - 1) / 2

    v_dev_max = C.V_dev
    u_s = C.U_strong
    u_w = C.U_weak
    u_o = C.U_no_flap
    V_max = C.V_max
    vustar = V_max + g - u_s + v_dev_max
    vlstar = -V_max + g - u_s - v_dev_max
    base = v_dev_max != 0
    cond1right = V_max >= vustar
    cond5right = vlstar >= -V_max
    condnew = vustar > -V_max and V_max > vlstar
    
    v = state_space[:,1]
    V_dev = np.arange(-v_dev_max, v_dev_max + 1)
    vo = np.clip(v + u_o - g, -V_max, V_max)
    vw = np.clip(v + u_w - g, -V_max, V_max)
    vsbase = v + u_s - g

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
    
    #first_zero_masks[0] → first zero at d₂
    #first_zero_masks[1] → first zero at d₃
    #first_zero_masks[M-2] → first zero at dₘ
    #first_zero_masks[M-1] → no zeros from d₂

    first_zero_masks = generate_d_zero_masks(state_space)

    vmaxmask = (v >= vustar) | (v <= vlstar)
    vnew = (v < vustar) & (v > vlstar)

    if base and (cond1right or cond5right): #case max
        maxsd = ((~passing) & (~can_spawn) & (vmaxmask)) # drifting, no spawn
        maxsp = ((passing) & (~can_spawn) & (~terminal) & (vmaxmask)) # passing, no spawn

        maxSd = [None] * (M - 1)
        maxSp = [None] * (M - 1)
        for i in range(M - 1):
            maxSd[i] = (vmaxmask & can_spawn & (~passing) & first_zero_masks[i])
            maxSp[i] = (vmaxmask & can_spawn & (passing) & first_zero_masks[i+1] & (~terminal))

        #no spawn cases, no bifurcation
        #get indeces
        indices_maxsd = np.nonzero(maxsd)[0]
        indices_maxsp = np.nonzero(maxsp)[0]

        #drifting, no spawn
        j_states_maxsd = state_space[indices_maxsd]
        Nsd = len(j_states_maxsd)
        j_states_maxsd[:,0] = np.clip(np.sum(j_states_maxsd[:, :2], axis=1),0, Y -1)
        j_states_maxsd[:,2] -= 1
        j_states_maxsd = np.tile(j_states_maxsd, (3, 1))
        actions_sd = np.hstack([
            np.full(Nsd, 0),   # no flap → action 0
            np.full(Nsd, 1),   # weak    → action 1
            np.full(Nsd, 2)    # strong  → action 2
        ])
        i_states_maxsd = np.tile(indices_maxsd, 3)
        j_states_maxsd[0:Nsd, 1] = vo[indices_maxsd]
        j_states_maxsd[Nsd:2*Nsd, 1] = vw[indices_maxsd]
        j_states_maxsd[2*Nsd:3*Nsd, 1] = V_max


        #passing, no spwan
        j_states_maxsp = shift_obstacles_no_reuse(state_space[indices_maxsp])
        Nsp = len(j_states_maxsp)
        j_states_maxsp[:,0] = np.clip(np.sum(j_states_maxsp[:, :2], axis=1),0, Y -1)
        j_states_maxsp[:,2] -= 1
        j_states_maxsp = np.tile(j_states_maxsp, (3, 1))
        actions_sp = np.hstack([
            np.full(Nsp, 0),   # no flap → action 0
            np.full(Nsp, 1),   # weak    → action 1
            np.full(Nsp, 2)    # strong  → action 2
        ])
        i_states_maxsp = np.tile(indices_maxsp, 3)
        j_states_maxsp[0:Nsp, 1] = vo[indices_maxsp]
        j_states_maxsp[Nsp:2*Nsp, 1] = vw[indices_maxsp]
        j_states_maxsp[2*Nsp:3*Nsp, 1] = V_max

        src_idx = np.hstack([i_states_maxsd, i_states_maxsp])
        actions = np.hstack([actions_sd, actions_sp])
        dest_states = np.concatenate([j_states_maxsd, j_states_maxsp], axis = 0)
        dest_states_struct = dest_states.view(dtype).reshape(-1)
        dest_idx = np.fromiter((state_to_idx[s.tobytes()] for s in dest_states_struct), dtype=np.int32)

        P[src_idx, dest_idx, actions] = 1

        #can spawn case, bifurcation
        maskspecialSd = maxSd[0] & (spawn_cert)

        #get indeces
        indices_maxSd1 = np.nonzero(maskspecialSd)[0]

        #fast check they are not empty to go forward
        #drifting, spawn certain
        if indices_maxSd1.any():                #write an else condition to see if it ever fails
           
            #compute j vectors
            #now for each i make a number of copies accordind to length of heights + 1 for the no spawn case
            #drifting      
            j_states_maxSd = state_space[indices_maxSd1]
            NSd = len(j_states_maxSd)
            j_states_maxSd[:,0] = np.clip(np.sum(j_states_maxSd[:, :2], axis=1),0, Y -1)
            j_states_maxSd[:,2] -= 1
            j_states_maxSd = np.tile(j_states_maxSd, (3, 1))
            actions_Sd = np.repeat(np.array([0,1,2]), NSd)
            actions_Sd = np.tile(actions_Sd, height_scenarios - 1)
            j_states_maxSd[0:NSd, 1] = vo[indices_maxSd1]
            j_states_maxSd[NSd:2*NSd, 1] = vw[indices_maxSd1]
            j_states_maxSd[2*NSd:3*NSd, 1] = V_max
            j_states_maxSd = np.tile(j_states_maxSd, (height_scenarios - 1, 1))
            heights_Sd = np.hstack([
                np.full(3*NSd, h) for h in heights
            ])
            s_free_Sd = np.repeat(X - 1, 3 * NSd * (height_scenarios - 1))
            j_states_maxSd[:, 3] = s_free_Sd
            j_states_maxSd[:, 3 + M] = heights_Sd
            
            i_states_maxSd = np.tile(indices_maxSd1, 3*height_scenarios - 3)
            dest_states_maxS_struct = j_states_maxSd.view(dtype).reshape(-1)
            dest_idx_maxS = np.fromiter((state_to_idx[s.tobytes()] for s in dest_states_maxS_struct), dtype = np.int32)

            P[i_states_maxSd, dest_idx_maxS, actions_Sd] = 1 / (height_scenarios - 1)

        indices_maxSd = [None] * (M - 1)
        indices_maxSp = [None] * (M - 1)
        indices_maxSd[0] = np.nonzero(maxSd[0] & (~spawn_cert))[0]
        indices_maxSp[0] = np.nonzero(maxSp[0])[0]
        for i in range(1, M - 1, 1):
            indices_maxSd[i] = np.nonzero(maxSd[i])[0]
            indices_maxSp[i] = np.nonzero(maxSp[i])[0]
        for i in range(M - 1):
            #fast check they are not empty to go forward
            #drifting, spawn
            if indices_maxSd[i].any():                #write an else condition to see if it ever fails
                #pre-extract state arrays               
                #compute j vectors
                #now for each i make a number of copies accordind to length of heights + 1 for the no spawn case
                #drifting      
                j_states_maxSd = state_space[indices_maxSd[i]]
                NSd = len(j_states_maxSd)
                j_states_maxSd[:,0] = np.clip(np.sum(j_states_maxSd[:, :2], axis=1),0, Y -1)
                j_states_maxSd[:,2] -= 1
                j_states_maxSd = np.tile(j_states_maxSd, (3, 1))
                actions_Sd = np.repeat(np.array([0,1,2]), NSd)
                actions_Sd = np.tile(actions_Sd, height_scenarios)
                j_states_maxSd[0:NSd, 1] = vo[indices_maxSd[i]]
                j_states_maxSd[NSd:2*NSd, 1] = vw[indices_maxSd[i]]
                j_states_maxSd[2*NSd:3*NSd, 1] = V_max
                j_states_maxSd = np.tile(j_states_maxSd, (height_scenarios,1))
                heights_Sd = np.hstack([
                    np.full(6*NSd, heights[0]),
                    *[np.full(3*NSd, h) for h in heights[1:]]
                ])
                s_free_Sd = np.tile(s_free[indices_maxSd[i]] + 1, 3 * (height_scenarios - 1))
                s_free_Sd = np.hstack([
                    np.full(3 * NSd, 0),
                    s_free_Sd
                ])
                j_states_maxSd[:, 3 + i] = s_free_Sd
                j_states_maxSd[:, 3 + i + M] = heights_Sd
                
                i_states_maxSd = np.tile(indices_maxSd[i], 3 * height_scenarios)
                spawn_prob_Sd_vec = spawn_prob[indices_maxSd[i]]
                spawn_prob_Sd = np.tile(spawn_prob_Sd_vec, 3 * (height_scenarios - 1))
                spawn_prob_Sd = np.hstack([
                    np.tile(1 - spawn_prob_Sd_vec, 3),
                    spawn_prob_Sd / (height_scenarios - 1)
                ])
            
            else:
                i_states_maxSd = np.empty((0,), dtype=np.int32)
                actions_Sd = np.empty((0,), dtype=np.int32)
                j_states_maxSd = np.empty((0, 2*M + 2), dtype=np.int32)
                spawn_prob_Sd = np.empty((0,), dtype=np.int32)
                
            #passing spawn
            if indices_maxSp[i].any():

                #compute j vectors
                #passing
                j_states_maxSp = shift_obstacles_no_reuse(state_space[indices_maxSp[i]])
                NSp = len(j_states_maxSp)
                j_states_maxSp[:,0] = np.clip(np.sum(j_states_maxSp[:, :2], axis=1),0, Y -1)
                j_states_maxSp[:,2] -= 1
                j_states_maxSp = np.tile(j_states_maxSp, (3, 1))
                actions_Sp = np.repeat(np.array([0,1,2]), NSp)
                actions_Sp = np.tile(actions_Sp, height_scenarios)
                j_states_maxSp[0:NSp, 1] = vo[indices_maxSp[i]]
                j_states_maxSp[NSp:2*NSp, 1] = vw[indices_maxSp[i]]
                j_states_maxSp[2*NSp:3*NSp, 1] = V_max
                j_states_maxSp = np.tile(j_states_maxSp, (height_scenarios,1))
                heights_Sp = np.hstack([
                    np.full(6*NSp, heights[0]),
                    *[np.full(3*NSp, h) for h in heights[1:]]
                ])
                s_free_Sp = np.tile(s_free[indices_maxSp[i]] + 1, 3 * (height_scenarios - 1))
                s_free_Sp = np.hstack([
                    np.full(3 * NSp, 0),
                    s_free_Sp
                ])
                j_states_maxSp[:, 3 + i] = s_free_Sp
                j_states_maxSp[:, 3 + i + M] = heights_Sp
                i_states_maxSp = np.tile(indices_maxSp[i], 3 * height_scenarios)
                spawn_prob_Sp_vec = spawn_prob[indices_maxSp[i]]
                spawn_prob_Sp = np.tile(spawn_prob_Sp_vec, 3 * (height_scenarios - 1))
                spawn_prob_Sp = np.hstack([
                    np.tile(1 - spawn_prob_Sp_vec, 3),
                    spawn_prob_Sp / (height_scenarios - 1)
                ])
            
            else:
                i_states_maxSp = np.empty((0,), dtype=np.int32)
                actions_Sp = np.empty((0,), dtype=np.int32)
                j_states_maxSp = np.empty((0, 2*M + 2), dtype=np.int32)
                spawn_prob_Sp = np.empty((0,), dtype=np.int32)


            src_idx_maxS = np.hstack((
                i_states_maxSd,
                i_states_maxSp
            ))

            actions_maxS = np.hstack((
                actions_Sd,
                actions_Sp
            ))

            dest_states_maxS = np.concatenate([
                j_states_maxSd,
                j_states_maxSp
            ], axis = 0)

            dest_states_maxS_struct = dest_states_maxS.view(dtype).reshape(-1)
            dest_idx_maxS = np.fromiter((state_to_idx[s.tobytes()] for s in dest_states_maxS_struct), dtype = np.int32)

            spawn_prob_maxS = np.hstack((
                spawn_prob_Sd,
                spawn_prob_Sp
            ))

            P[src_idx_maxS, dest_idx_maxS, actions_maxS] = spawn_prob_maxS
    #(base and (cond2right or cond4right)) or cond3right
    if condnew: #case special
        maxsd = ((~passing) & (~can_spawn) & (vnew)) # drifting, no spawn
        maxsp = ((passing) & (~can_spawn) & (~terminal) & (vnew)) # passing, no spawn

        maxSd = [None] * (M - 1)
        maxSp = [None] * (M - 1)
        for i in range(M - 1):
            maxSd[i] = ((vnew) & can_spawn & (~passing) & first_zero_masks[i])
            maxSp[i] = ((vnew) & can_spawn & (passing) & first_zero_masks[i+1] & (~terminal))

        #no spawn cases, no bifurcation
        #get indeces
        indices_maxsd = np.nonzero(maxsd)[0]
        indices_maxsp = np.nonzero(maxsp)[0]

        #drifting
        j_states_maxsd = state_space[indices_maxsd]
        Nsd = len(j_states_maxsd)
        j_states_maxsd[:,0] = np.clip(np.sum(j_states_maxsd[:, :2], axis=1),0, Y -1)
        j_states_maxsd[:,2] -= 1
        v_scenarios = 2 + 2*v_dev_max + 1
        j_states_maxsd = np.tile(j_states_maxsd, (v_scenarios, 1))
        actions_sd_s = np.full((v_scenarios - 2) * Nsd, 2)
        probs_sd_s = np.full((v_scenarios - 2) * Nsd, 1 / (2*v_dev_max + 1))
        actions_sd = np.hstack([
            np.full(Nsd, 0),   # no flap → action 0
            np.full(Nsd, 1),   # weak    → action 1
            actions_sd_s    # strong  → action 2
        ])
        probs_sd = np.hstack([
            np.full(2 * Nsd, 1),
            probs_sd_s
        ])
        i_states_maxsd = np.tile(indices_maxsd, v_scenarios)
        j_states_maxsd[0:Nsd, 1] = vo[indices_maxsd]
        j_states_maxsd[Nsd:2*Nsd, 1] = vw[indices_maxsd]
        for dev in range(v_scenarios - 2):
            start = (2 + dev) * Nsd
            end = (3 + dev) * Nsd
            j_states_maxsd[start:end, 1] = np.clip(vsbase[indices_maxsd] + V_dev[dev], -V_max, V_max)

        #passing
        j_states_maxsp = shift_obstacles_no_reuse(state_space[indices_maxsp])
        Nsp = len(j_states_maxsp)
        j_states_maxsp[:,0] = np.clip(np.sum(j_states_maxsp[:, :2], axis=1),0, Y -1)
        j_states_maxsp[:,2] -= 1
        j_states_maxsp = np.tile(j_states_maxsp, (v_scenarios, 1))
        actions_sp_s = np.full((v_scenarios - 2) * Nsp, 2)
        probs_sp_s = np.full((v_scenarios - 2) * Nsp, 1 / (2*v_dev_max + 1))
        actions_sp = np.hstack([
            np.full(Nsp, 0),   # no flap → action 0
            np.full(Nsp, 1),   # weak    → action 1
            actions_sp_s    # strong  → action 2
        ])
        probs_sp = np.hstack([
            np.full(2 * Nsp, 1),
            probs_sp_s
        ])
        i_states_maxsp = np.tile(indices_maxsp, v_scenarios)
        j_states_maxsp[0:Nsp, 1] = vo[indices_maxsp]
        j_states_maxsp[Nsp:2*Nsp, 1] = vw[indices_maxsp]
        for dev in range(v_scenarios - 2):
            start = (2 + dev) * Nsp
            end = (3 + dev) * Nsp
            j_states_maxsp[start:end, 1] = np.clip(vsbase[indices_maxsp] + V_dev[dev], -V_max, V_max)

        src_idx = np.hstack([i_states_maxsd, i_states_maxsp])
        dest_states = np.concatenate([j_states_maxsd, j_states_maxsp], axis = 0)
        dest_states_struct = dest_states.view(dtype).reshape(-1)
        dest_idx = np.fromiter((state_to_idx[s.tobytes()] for s in dest_states_struct), dtype = np.int32)
        actions = np.hstack([actions_sd, actions_sp])
        probs_s = np.hstack([probs_sd, probs_sp])

        np.add.at(P, (src_idx, dest_idx, actions), probs_s)

        #the two operations have been the same for both expect first line, so maybe i can condense it partially
        # i = 0 is d2 = 0
        #can spawn case, bifurcation
        maskspecialSd = maxSd[0] & (spawn_cert)

        #get indeces
        indices_maxSd1 = np.nonzero(maskspecialSd)[0]

        #fast check they are not empty to go forward
        #drifting, spawn certain
        if indices_maxSd1.any():                #write an else condition to see if it ever fails
            
            #compute j vectors
            #now for each i make a number of copies accordind to length of heights + 1 for the no spawn case
            #drifting      
            j_states_maxSd = state_space[indices_maxSd1]
            NSd = len(j_states_maxSd)
            j_states_maxSd[:,0] = np.clip(np.sum(j_states_maxSd[:, :2], axis=1),0, Y -1)
            j_states_maxSd[:,2] -= 1
            j_states_maxSd = np.tile(j_states_maxSd, (v_scenarios, 1))
            actions_Sd_s = np.full((v_scenarios - 2) * NSd, 2)
            probs_Sd_s = np.full((v_scenarios - 2) * NSd, 1 / (2*v_dev_max + 1))
            actions_Sd = np.hstack([
                    np.full(NSd, 0),   # no flap → action 0
                    np.full(NSd, 1),   # weak    → action 1
                    actions_Sd_s    # strong  → action 2
                ])
            actions_Sd = np.tile(actions_Sd, height_scenarios - 1)
            probs_Sd_actions = np.hstack([
                    np.full(2 * NSd, 1),
                    probs_Sd_s
                ])
            probs_Sd = np.tile(probs_Sd_actions, height_scenarios - 1)
            j_states_maxSd[0:NSd, 1] = vo[indices_maxSd1]
            j_states_maxSd[NSd:2*NSd, 1] = vw[indices_maxSd1]
            for dev in range(v_scenarios - 2):
                    start = (2 + dev) * NSd
                    end = (3 + dev) * NSd
                    j_states_maxSd[start:end, 1] = np.clip(vsbase[indices_maxSd1] + V_dev[dev], -V_max, V_max)
            j_states_maxSd = np.tile(j_states_maxSd, (height_scenarios - 1, 1))
            heights_Sd = np.hstack([
                np.full(v_scenarios*NSd, h) for h in heights
            ])
            s_free_Sd = np.repeat(X - 1, v_scenarios * NSd * (height_scenarios - 1))
            
            j_states_maxSd[:, 3] = s_free_Sd
            j_states_maxSd[:, 3 + M] = heights_Sd
            
            i_states_maxSd = np.tile(indices_maxSd1, v_scenarios * (height_scenarios - 1))
            dest_states_maxS_struct = j_states_maxSd.view(dtype).reshape(-1)
            dest_idx_maxS = np.fromiter((state_to_idx[s.tobytes()] for s in dest_states_maxS_struct), dtype = np.int32)
            tot_prob = probs_Sd / (height_scenarios - 1)

            np.add.at(P, (i_states_maxSd, dest_idx_maxS, actions_Sd), tot_prob)

        indices_maxSd = [None] * (M - 1)
        indices_maxSp = [None] * (M - 1)
        indices_maxSd[0] = np.nonzero(maxSd[0] & (~spawn_cert))[0]
        indices_maxSp[0] = np.nonzero(maxSp[0])[0]
        for i in range(1, M - 1, 1):
            indices_maxSd[i] = np.nonzero(maxSd[i])[0]
            indices_maxSp[i] = np.nonzero(maxSp[i])[0]
        for i in range(M - 1):
            #fast check they are not empty to go forward
            if indices_maxSd[i].any():                #write an else condition to see if it ever fails
                
                #compute j vectors
                #now for each i make a number of copies accordind to length of heights + 1 for the no spawn case
                #drifting      
                j_states_maxSd = state_space[indices_maxSd[i]]
                NSd = len(j_states_maxSd)
                j_states_maxSd[:,0] = np.clip(np.sum(j_states_maxSd[:, :2], axis=1),0, Y -1)
                j_states_maxSd[:,2] -= 1
                j_states_maxSd = np.tile(j_states_maxSd, (v_scenarios, 1))
                actions_Sd_s = np.full((v_scenarios - 2) * NSd, 2)
                probs_Sd_s = np.full((v_scenarios - 2) * NSd, 1 / (2*v_dev_max + 1))
                actions_Sd = np.hstack([
                    np.full(NSd, 0),   # no flap → action 0
                    np.full(NSd, 1),   # weak    → action 1
                    actions_Sd_s    # strong  → action 2
                ])
                actions_Sd = np.tile(actions_Sd, height_scenarios)
                probs_Sd_actions = np.hstack([
                    np.full(2 * NSd, 1),
                    probs_Sd_s
                ])
                probs_Sd_actions = np.tile(probs_Sd_actions, height_scenarios)
                j_states_maxSd[0:NSd, 1] = vo[indices_maxSd[i]]
                j_states_maxSd[NSd:2*NSd, 1] = vw[indices_maxSd[i]]
                for dev in range(v_scenarios - 2):
                    start = (2 + dev) * NSd
                    end = (3 + dev) * NSd
                    j_states_maxSd[start:end, 1] = np.clip(vsbase[indices_maxSd[i]] + V_dev[dev], -V_max, V_max)
                j_states_maxSd = np.tile(j_states_maxSd, (height_scenarios, 1))

                heights_Sd = np.hstack([
                    np.full(2*(v_scenarios)*NSd, heights[0]),
                    *[np.full(v_scenarios*NSd, h) for h in heights[1:]]
                ])
                s_free_Sd = np.tile(s_free[indices_maxSd[i]] + 1, v_scenarios * (height_scenarios - 1))
                s_free_Sd = np.hstack([
                    np.full(v_scenarios * NSd, 0),
                    s_free_Sd
                ])
                j_states_maxSd[:, 3 + i] = s_free_Sd
                j_states_maxSd[:, 3 + i + M] = heights_Sd
                
                i_states_maxSd = np.tile(indices_maxSd[i], v_scenarios * height_scenarios)
                spawn_prob_Sd_vec = spawn_prob[indices_maxSd[i]]
                spawn_prob_Sd = np.tile(spawn_prob_Sd_vec, v_scenarios * (height_scenarios - 1))
                spawn_prob_Sd = np.hstack([
                    np.tile(1 - spawn_prob_Sd_vec, v_scenarios),
                    spawn_prob_Sd / (height_scenarios - 1)
                ])

                probs_Sd = spawn_prob_Sd * probs_Sd_actions

            else:
                i_states_maxSd = np.empty((0,), dtype=np.int32)
                actions_Sd = np.empty((0,), dtype=np.int32)
                j_states_maxSd = np.empty((0, 2*M + 2), dtype=np.int32)
                probs_Sd = np.empty((0,), dtype=np.int32)
                
            if indices_maxSp[i].any():

                #compute j vectors
                #passing
                j_states_maxSp = shift_obstacles_no_reuse(state_space[indices_maxSp[i]])
                NSp = len(j_states_maxSp)
                j_states_maxSp[:,0] = np.clip(np.sum(j_states_maxSp[:, :2], axis=1),0, Y -1)
                j_states_maxSp[:,2] -= 1
                j_states_maxSp = np.tile(j_states_maxSp, (v_scenarios, 1))
                actions_Sp_s = np.full((v_scenarios - 2) * NSp, 2)
                probs_Sp_s = np.full((v_scenarios - 2) * NSp, 1 / (2*v_dev_max + 1))
                actions_Sp = np.hstack([
                    np.full(NSp, 0),   # no flap → action 0
                    np.full(NSp, 1),   # weak    → action 1
                    actions_Sp_s    # strong  → action 2
                ])
                actions_Sp = np.tile(actions_Sp, height_scenarios)
                probs_Sp_actions = np.hstack([
                    np.full(2 * NSp, 1),
                    probs_Sp_s
                ])
                probs_Sp_actions = np.tile(probs_Sp_actions, height_scenarios)
                j_states_maxSp[0:NSp, 1] = vo[indices_maxSp[i]]
                j_states_maxSp[NSp:2*NSp, 1] = vw[indices_maxSp[i]]
                for dev in range(v_scenarios - 2):
                    start = (2 + dev) * NSp
                    end = (3 + dev) * NSp
                    j_states_maxSp[start:end, 1] = np.clip(vsbase[indices_maxSp[i]] + V_dev[dev], -V_max, V_max)
                j_states_maxSp = np.tile(j_states_maxSp, (height_scenarios, 1))

                heights_Sp = np.hstack([
                    np.full(2*(v_scenarios)*NSp, heights[0]),
                    *[np.full(v_scenarios*NSp, h) for h in heights[1:]]
                ])
                s_free_Sp = np.tile(s_free[indices_maxSp[i]] + 1, v_scenarios * (height_scenarios - 1))
                s_free_Sp = np.hstack([
                    np.full(v_scenarios * NSp, 0),
                    s_free_Sp
                ])
                j_states_maxSp[:, 3 + i] = s_free_Sp
                j_states_maxSp[:, 3 + i + M] = heights_Sp
                i_states_maxSp = np.tile(indices_maxSp[i], v_scenarios * height_scenarios)
                spawn_prob_Sp_vec = spawn_prob[indices_maxSp[i]]
                spawn_prob_Sp = np.tile(spawn_prob_Sp_vec, v_scenarios * (height_scenarios - 1))
                spawn_prob_Sp = np.hstack([
                    np.tile(1 - spawn_prob_Sp_vec, v_scenarios),
                    spawn_prob_Sp / (height_scenarios - 1)
                ])

                probs_Sp = spawn_prob_Sp * probs_Sp_actions

            else:
                i_states_maxSp = np.empty((0,), dtype=np.int32)
                actions_Sp = np.empty((0,), dtype=np.int32)
                j_states_maxSp = np.empty((0, 2*M + 2), dtype=np.int32)
                probs_Sp = np.empty((0,), dtype=np.int32)
            
            src_idx_maxS = np.hstack([
                i_states_maxSd,
                i_states_maxSp
            ])

            actions_maxS = np.hstack([
                actions_Sd,
                actions_Sp
            ])

            dest_states_maxS = np.concatenate([
                j_states_maxSd,
                j_states_maxSp
            ], axis = 0)
            
            dest_states_maxS_struct = dest_states_maxS.view(dtype).reshape(-1)
            dest_idx_maxS = np.fromiter((state_to_idx[s.tobytes()] for s in dest_states_maxS_struct), dtype = np.int32)

            spawn_prob_maxS = np.hstack([
                probs_Sd,
                probs_Sp
            ])

            np.add.at(P, (src_idx_maxS, dest_idx_maxS, actions_maxS), spawn_prob_maxS)

    return P