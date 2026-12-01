import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def train_and_plot(X, lengths, config, n_iter= 1000, random_state = 42, get_model = False):
    """
    Trains the model and plots the inferred distributions
    """
    model = CGStHMM(3, config=config, n_iter=n_iter, random_state=random_state)
    model.fit(X, lengths)
    model.plot_distbr()
    model.plot_transmat()
    if get_model:
        return model
    return

def process_data(list_of_all_trials_path, get_all_variables = False):
    """
    For a single fly, give the path to all its csv trials... Function will return the input matrix of [V_fwd, heading] for CGStHMM
    """
    dfs = [pd.read_csv(path) for path in list_of_all_trials_path]

    number = 1
    V = []

    CENTER = np.array([500.0, 500.0])
    RESET_JUMP = 80.0
    MAX_PHYSICAL_SPEED = 25.0 # mm/s threshold to detect tracking errors

    for i, (path, df) in enumerate(zip(list_of_all_trials_path, dfs)):

        # 1. Align Time Fix
        df['currTime'] = df['currTime'].shift(1)
        df = df.dropna(subset=['currTime']).reset_index(drop=True)
        dfs[i] = df

        arena_x = df['x'].values.astype(float)
        arena_y = df['y'].values.astype(float)

        n = len(arena_x)
        stitched_x = np.zeros(n)
        stitched_y = np.zeros(n)
        pos = np.array([0.0, 0.0])

        ignore_frames = 0
        teleports = 0
        tracking_errors = 0

        # =========================================================
        # CONTINUOUS STITCHING WITH JUMP CLASSIFICATION
        # =========================================================
        for j in range(1, n):
            delta = np.array([
                arena_x[j] - arena_x[j-1],
                arena_y[j] - arena_y[j-1]
            ])

            # Calculate instantaneous raw speed to detect non-physical jumps
            dt_step = df['currTime'].iloc[j] - df['currTime'].iloc[j-1]
            if dt_step <= 0 or pd.isna(dt_step):
                dt_step = 0.2  # Fallback

            raw_speed = np.linalg.norm(delta) / dt_step

            # Detect Abrupt Jump (Speed > 25 mm/s or large absolute distance)
            if raw_speed > MAX_PHYSICAL_SPEED or np.abs(delta[0]) > RESET_JUMP or np.abs(delta[1]) > RESET_JUMP:

                # Check radius to distinguish Teleportation vs Tracking Error
                P_new = np.array([arena_x[j], arena_y[j]])
                r_new = np.linalg.norm(CENTER - P_new)

                if 230 <= r_new <= 270:
                    teleports += 1
                else:
                    tracking_errors += 1

                # Freeze position to prevent velocity spikes
                stitched_x[j] = pos[0]
                stitched_y[j] = pos[1]
                ignore_frames = 1 # Ignore the settling frame
                continue

            # Skip CV Tracking Settle Artifact following a jump
            if ignore_frames > 0:
                stitched_x[j] = pos[0]
                stitched_y[j] = pos[1]
                ignore_frames -= 1
                continue

            # Normal Step Integration
            r_vec = CENTER - np.array([arena_x[j], arena_y[j]])
            r_norm = np.linalg.norm(r_vec)

            if r_norm > 1e-9:
                r_hat = r_vec / r_norm
                t_hat = np.array([-r_hat[1], r_hat[0]])

                pos += np.array([
                    np.dot(delta, t_hat),
                    np.dot(delta, r_hat)
                ])

            stitched_x[j] = pos[0]
            stitched_y[j] = pos[1]

        df['heading'] = 180/np.pi*(np.arctan2(500 - df["x"], 500 - df["y"]) - \
                  np.arctan2(np.cos(df["heading"]*np.pi/180), np.sin(df["heading"]*np.pi/180)))
        df["heading"] = np.where(df["heading"] < 0, df["heading"] + 360, df["heading"])
        df['x'] = stitched_x
        df['y'] = stitched_y

        # =========================================================
        # VELOCITY CALCULATIONS
        # =========================================================
        dt = df['currTime'].diff()
        dt = dt.replace(0, np.nan)

        df['V_fwd'] = df['x'].diff() / dt
        df['V_trns'] = df['y'].diff() / dt

        df['V_fwd'] = df['V_fwd'].bfill().fillna(0)
        df['V_trns'] = df['V_trns'].bfill().fillna(0)

        df['U'] = np.sqrt(df['V_fwd']**2 + df['V_trns']**2)

        V.append(df)

    # Remove Inactivity, construct X
    dfx = pd.concat(dfs)
    inactivity_tagger(V)
    inactivity_tagger(dfs)

    max_v_fwd, min_v_fwd = dfx['V_fwd'].agg(['max','min'])
    max_v_trns, min_v_trns = dfx['V_trns'].agg(['max','min'])

    print(f"Max V_fwd: {max_v_fwd:.2f}, Min V_fwd: {min_v_fwd:.2f}")
    print(f"Max V_trns: {max_v_trns:.2f}, Min V_trns: {min_v_trns:.2f}")

    data = [np.concatenate([dfs[i]["V_fwd"][dfs[i]["inactivity"] == 0].to_numpy() for i in range(len(V))]),
            np.concatenate([dfs[i]["heading"][dfs[i]["inactivity"] == 0].to_numpy() for i in range(len(V))])]
    X = np.column_stack(data)
    X[:, 1] = np.where(X[:, 1] >= 180, X[:,1] - 360, X[:,1])
    lengths = [len(dfs[i]["V_fwd"][dfs[i]["inactivity"] == 0]) for i in range(len(V))]

    if get_all_variables:
        return X, lengths, V, dfs
    else:
        return X, lengths

def inactivity_tagger(V, min_length = 10, u_thr = 1) :
    """
    Find intervals of minimum length k in which fly speed is less than a given threshold at all points
    """
    if 'inactivity' in V[0]:
        return

    add_speeds(V)

    for v in V:
        U = (v["U"].to_numpy() < u_thr).astype(np.int8)
        U = np.pad(U, (1, 1))
        diff = np.diff(U)
        s = np.where(diff == 1)[0]
        e = np.where(diff == -1)[0]
        mask = e - s >= min_length
        s = s[mask]
        e = e[mask]
        diff[:] = 0

        for ss, ee in zip(s,e) :
            diff[ss:ee] = 1

        v["inactivity"] = diff[:-1]

def add_speeds(V) :
    """
    Adds speed column "U" to all v in V if not present already
    """
    if 'U' not in V[0]:
        for v in V:
            v['U'] = np.sqrt(v['V_fwd']**2 + v['V_trns']**2)
    return
