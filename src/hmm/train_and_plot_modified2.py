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
    # Import all trials
    dfs = [pd.read_csv(path) for path in list_of_all_trials_path]

    number = 1
    V=[]

    # ---- ADD THIS BLOCK ----

    CENTER = np.array([500.0, 500.0])
    RESET_JUMP = 80.0
    MIDDLE_RADIUS = 250   # <-- set this correctly

    # Attach Velocities
    for df in dfs :
        V_fwd=[]
        V_trns=[]

        arena_x = df['x'].values.astype(float)
        arena_y = df['y'].values.astype(float)

        n = len(arena_x)

        stitched_x = np.zeros(n)
        stitched_y = np.zeros(n)

        pos = np.array([0.0, 0.0])

        # Detect reset indices first
        dx = np.diff(arena_x)
        dy = np.diff(arena_y)
        jumps = np.where((np.abs(dx) > RESET_JUMP) |
                        (np.abs(dy) > RESET_JUMP))[0] + 1

        run_starts = np.concatenate(([0], jumps))

        run_id = 0
        next_run_idx = run_starts[1] if len(run_starts) > 1 else None

        for i in range(1, n):

            # =========================
            # START OF NEW RUN
            # =========================
            if next_run_idx is not None and i == next_run_idx:

                # First point of new run
                P = np.array([arena_x[i], arena_y[i]])

                vec = P - CENTER
                norm = np.linalg.norm(vec)

                if norm > 1e-9:
                    unit_vec = vec / norm
                    intersection = CENTER + MIDDLE_RADIUS * unit_vec

                    # Compute delta from intersection to first actual point
                    delta = P - intersection

                    r_vec = CENTER - P
                    r_hat = r_vec / np.linalg.norm(r_vec)
                    t_hat = np.array([-r_hat[1], r_hat[0]])

                    pos += np.array([
                        np.dot(delta, t_hat),
                        np.dot(delta, r_hat)
                    ])

                stitched_x[i] = pos[0]
                stitched_y[i] = pos[1]

                run_id += 1
                next_run_idx = (
                    run_starts[run_id+1]
                    if run_id+1 < len(run_starts)
                    else None
                )
                continue

            # =========================
            # NORMAL STEP
            # =========================
            delta = np.array([
                arena_x[i] - arena_x[i-1],
                arena_y[i] - arena_y[i-1]
            ])

            # Skip reset jump itself
            if np.abs(delta[0]) > RESET_JUMP or np.abs(delta[1]) > RESET_JUMP:
                stitched_x[i] = pos[0]
                stitched_y[i] = pos[1]
                continue

            r_vec = CENTER - np.array([arena_x[i], arena_y[i]])
            r_norm = np.linalg.norm(r_vec)

            if r_norm > 1e-9:
                r_hat = r_vec / r_norm
                t_hat = np.array([-r_hat[1], r_hat[0]])

                pos += np.array([
                    np.dot(delta, t_hat),
                    np.dot(delta, r_hat)
                ])

            stitched_x[i] = pos[0]
            stitched_y[i] = pos[1]

        df['heading'] = 180/pi*(np.arctan2(500 - df["x"], 500 - df["y"]) - \
                  np.arctan2(np.cos(df["heading"]*pi/180), np.sin(df["heading"]*pi/180)))
        df["heading"] = np.where(df["heading"] < 0, df["heading"] + 360, df["heading"])
        df['x'] = stitched_x
        df['y'] = stitched_y

    # ---- END BLOCK ----

        for i in range (len(df['x'])-1):
            del_t = df['currTime'][i+1] - df['currTime'][i]
            del_fwd = df['x'][i+1] - df['x'][i]
            del_trns = df['y'][i+1] - df['y'][i]

            # if abs(del_trns) > 95 :
            #     if min_y-1 <= df['y'][i+1] <= 5 and 95 <= df['y'][i] <= max_y+1 :
            #       del_trns = max(df['y'][i+1] , 0) + max(100 - df['y'][i] , 0)
            #     else:
            #       del_trns = -(max(df['y'][i] , 0) + max(100 - df['y'][i+1] , 0))

            V_trns.append( (del_trns) / (del_t) ) ##V_trns (transient)
            V_fwd.append( (del_fwd) / (del_t) )   ##V_fwd (forward)

        df['V_fwd'] = V_fwd + [V_fwd[-1]]
        df['V_trns'] = V_trns + [V_trns[-1]]
        df['U'] = np.sqrt(df['V_fwd']**2 + df['V_trns']**2)

        # Take care of multi-frame speed artifacts by tracking loss 
        # 1. Calculate a rolling median with a wide window (15 frames)
        # min_periods=1 ensures the edges of the dataframe don't turn into NaNs
        rolling_baseline = df['U'].rolling(window=15, center=True, min_periods=1).median()

        # 2. Flag points that deviate massively from the rolling baseline
        # A deviation > 10 captures the sudden jumps while ignoring normal acceleration
        deviation = np.abs(df['U'] - rolling_baseline)
        multi_spike_mask = deviation > 10 

        # 3. Wipe the bad blocks across all velocity vectors
        df.loc[multi_spike_mask, ['U', 'V_fwd', 'V_trns']] = np.nan

        # 4. Interpolate to draw a smooth, linear bridge across the gap
        df[['U', 'V_fwd', 'V_trns']] = df[['U', 'V_fwd', 'V_trns']].interpolate(method='linear')

        # 1. Extract the columns and drop that last padded row
        df_vel = df[['V_fwd', 'V_trns']].iloc[:-1].copy()
        # 2. Assign the shortened time array as the index
        df_vel.index = df["currTime"].iloc[:-1]

        V.append(df_vel)

    # Remove Inactivity, construct X
    dfx = pd.concat(dfs)
    max_x, min_x = dfx['x'].agg(['max', 'min'])
    max_y, min_y = dfx['y'].agg(['max', 'min'])
    print(f"Max 'x' value: {max_x}, Min 'x' value: {min_x}")
    print(f"Max 'y' value: {max_y}, Min 'y' value: {min_y}")
    max_v_fwd, min_v_fwd = dfx['V_fwd'].agg(['max', 'min'])
    max_v_trns, min_v_trns = dfx['V_trns'].agg(['max', 'min'])
    print(f"Max 'V_fwd' value: {max_v_fwd}, Min 'V_fwd' value: {min_v_fwd}")
    print(f"Max 'V_trns' value: {max_v_trns}, Min 'V_trns' value: {min_v_trns}")
    print('V_fwd_max id: ', dfx['V_fwd'].idxmax(), 'V_fwd_min id: ', dfx['V_fwd'].idxmin())
    print('V_trns_max id: ', dfx['V_trns'].idxmax(), 'V_trns_min id: ', dfx['V_trns'].idxmin())
    inactivity_tagger(V)
    inactivity_tagger(dfs)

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
        U = np.pad(U, (1, 1))   ## pads left and right with zeros of length (left, right) respectively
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
