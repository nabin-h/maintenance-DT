import numpy as np
import pickle


def compute_rtg(rewards, gamma):
    rtg = np.zeros(len(rewards), dtype=float)
    running = 0.0
    for idx in reversed(range(len(rewards))):
        running = rewards[idx] + gamma * running
        rtg[idx] = running
    return rtg


def load_trajectories(filepath):
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def split_trajectories(trajectories, train_fraction=0.8, seed=42, shuffle=True):
    indices = np.arange(len(trajectories))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    split_index = int(train_fraction * len(trajectories))
    train_indices = indices[:split_index]
    val_indices = indices[split_index:]

    train_trajectories = [trajectories[i] for i in train_indices]
    val_trajectories = [trajectories[i] for i in val_indices]
    return train_trajectories, val_trajectories


def compute_prompt_statistics(trajectories):
    if not trajectories:
        raise ValueError("Cannot compute prompt statistics from an empty trajectory list.")

    rtg0 = np.asarray([float(traj["rtg"][0]) for traj in trajectories if len(traj["rtg"]) > 0], dtype=np.float64)
    if rtg0.size == 0:
        raise ValueError("Trajectories do not contain valid rtg[0] values.")

    topk = max(1, int(round(0.10 * rtg0.size)))
    sorted_rtg = np.sort(rtg0)
    return {
        "min": float(np.min(rtg0)),
        "max": float(np.max(rtg0)),
        "p10": float(np.percentile(rtg0, 10)),
        "p20": float(np.percentile(rtg0, 20)),
        "p25": float(np.percentile(rtg0, 25)),
        "median": float(np.percentile(rtg0, 50)),
        "p75": float(np.percentile(rtg0, 75)),
        "p80": float(np.percentile(rtg0, 80)),
        "p90": float(np.percentile(rtg0, 90)),
        "p95": float(np.percentile(rtg0, 95)),
        # Preserve the old cost-oriented statistic while adding a return-oriented one.
        "best10_mean": float(np.mean(sorted_rtg[:topk])),
        "best10_return_mean": float(np.mean(sorted_rtg[-topk:])),
        "mean": float(np.mean(rtg0)),
    }


def get_batch(
    trajectories,
    batch_size,
    max_len,
    device,
    return_scale=1.0,
    state_scale=1.0,
    sampling_strategy="random_start",
):
    # Dataset metadata/statistics do not require PyTorch. Import it only when
    # constructing training batches so dataset-only preparation can run from
    # the IQL environment without installing the DT training stack.
    import torch

    if sampling_strategy not in {"random_start", "full_episode"}:
        raise ValueError(
            "sampling_strategy must be 'random_start' or 'full_episode'."
        )

    num_trajectories = len(trajectories)
    batch_inds = np.random.choice(np.arange(num_trajectories), size=batch_size, replace=True)

    s, a, r, timesteps, mask = [], [], [], [], []

    for i in range(batch_size):
        traj = trajectories[batch_inds[i]]
        T_actual = len(traj['states'])
        if T_actual < 1:
            raise ValueError("Cannot sample an empty trajectory.")
        if sampling_strategy == "full_episode":
            if T_actual > max_len:
                raise ValueError(
                    "full_episode sampling requires max_len to be at least the "
                    f"trajectory length; got max_len={max_len}, length={T_actual}."
                )
            si = 0
        else:
            # Match the original DT implementation: every trajectory timestep,
            # including the final one, can be the start of a subsequence.
            si = np.random.randint(0, T_actual)

        s_seq = np.array(traj['states'][si: si + max_len], dtype=np.float32) / float(state_scale)
        a_seq = np.array(traj['actions'][si: si + max_len])
        r_seq = np.array(traj['rtg'][si: si + max_len], dtype=np.float32) / float(return_scale)
        t_seq = np.arange(si, si + s_seq.shape[0])

        pad_len = max_len - s_seq.shape[0]

        if pad_len > 0:
            s_seq = np.concatenate([np.zeros((pad_len, s_seq.shape[1])), s_seq], axis=0)
            a_seq = np.concatenate([np.zeros((pad_len, a_seq.shape[1])), a_seq], axis=0)
            r_seq = np.concatenate([np.zeros((pad_len,)), r_seq], axis=0)
            t_seq = np.concatenate([np.zeros((pad_len,)), t_seq], axis=0)

        mask_seq = np.concatenate([
            np.zeros((pad_len,), dtype=np.float32),
            np.ones((s_seq.shape[0] - pad_len,), dtype=np.float32)
        ])

        s.append(s_seq)
        a.append(a_seq)
        r.append(r_seq)
        timesteps.append(t_seq)
        mask.append(mask_seq)

    s = torch.tensor(np.stack(s), dtype=torch.float32).to(device)
    a = torch.tensor(np.stack(a), dtype=torch.float32).to(device)
    rtg = torch.tensor(np.stack(r), dtype=torch.float32).to(device)
    timesteps = torch.tensor(np.stack(timesteps), dtype=torch.long).to(device)
    mask = torch.tensor(np.stack(mask), dtype=torch.float32).to(device)

    return s, a, rtg, timesteps, mask
