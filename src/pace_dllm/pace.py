"""Elastic block decoding with prefix KV reuse."""

import numpy as np
import torch


def fit_horizon(distances, confidence, minimum, maximum, previous, keep_invalid):
    """Fit a binned logistic curve and locate its 0.5 confidence crossing."""
    default = previous if keep_invalid else maximum
    finite = np.isfinite(confidence) & (confidence >= 0) & (confidence <= 1)
    x, y = distances[finite], confidence[finite]
    if len(x) < 4:
        return default
    _, bins = np.unique(x // 2, return_inverse=True)
    counts = np.bincount(bins)
    if len(counts) < 4:
        return default
    x = np.bincount(bins, weights=x) / counts
    y = np.bincount(bins, weights=y) / counts
    edge = min(2, max(1, len(y) // 3))
    high, low = y[:edge].mean(), y[-edge:].mean()
    if high - low <= 0.001:
        return default
    if high <= 0.5:
        return previous if keep_invalid else minimum
    if low >= 0.5:
        return default

    epsilon = min(0.0001, (high - low) * 0.1)
    clipped = np.clip(y, low + epsilon, high - epsilon)
    log_odds = np.log((high - clipped) / (clipped - low))
    design = np.column_stack((x, np.ones_like(x)))
    try:
        (slope, intercept), *_ = np.linalg.lstsq(design, log_odds, rcond=None)
    except np.linalg.LinAlgError:
        return default
    if not np.isfinite(slope) or slope <= 0:
        return default
    center = -intercept / slope
    if not np.isfinite(center):
        return default
    crossing = center + np.log((high - 0.5) / (0.5 - low)) / slope
    return int(np.floor(np.clip(crossing, minimum, maximum) + 0.5))


def truncate_prefix(cache, length, dim):
    if hasattr(cache, "crop"):
        cache.crop(length)
        return cache
    return [tuple(tensor.narrow(dim, 0, length) for tensor in layer) for layer in cache]


def generate(model, ids, *, dream, mask_id, length, preset):
    prompt = ids.shape[1]
    tokens = torch.cat((ids, ids.new_full((1, length), mask_id)), dim=1)
    reasoning = preset == "reasoning"
    minimum, maximum = (16, 64) if dream or reasoning else (24, 36)
    boundary = 4 if dream or preset == "mbpp" else 0
    horizon = 32
    cursor = logical = 0
    segment_end = 0
    cache = None
    for step in range(length):
        logical = max(logical, cursor)
        start = prompt + cursor
        end = prompt + min(logical + horizon, length)
        if cursor >= segment_end:
            segment_start = cursor // 32 * 32 if dream else cursor
            segment_end = segment_start + (32 if dream else horizon)
            # Dream's prediction at position i uses the hidden state at i-1.
            prefix = max(0, prompt + segment_start - int(dream))
            base, cache = 0, None
        else:
            base = prefix

        query = tokens[:, base:]
        if dream:
            out = model.model(input_ids=query, past_key_values=cache, use_cache=True, return_dict=True)
            hidden = out.last_hidden_state
            left, right = start - base, end - base
            if left == 0:
                states = torch.cat((hidden[:, :1], hidden[:, :right - 1]), dim=1)
            else:
                states = hidden[:, left - 1:right - 1]
            logits = model.lm_head(states)[0]
        else:
            out = model(query, past_key_values=cache, use_cache=True)
            logits = out.logits[0, start - base:end - base]
            if not reasoning:
                logits = logits.double()
            if reasoning or preset == "humaneval":
                logits = logits.clone()
                logits[:, 126081] = -torch.inf
        cache = truncate_prefix(out.past_key_values, prefix, 1 if dream else -2)

        probabilities, predictions = logits.softmax(dim=-1).max(dim=-1)
        confidence = probabilities.float().cpu().numpy().astype(np.float64)
        masked = tokens[0, start:end].eq(mask_id).cpu().numpy()
        available = masked & np.isfinite(confidence)
        accepted = confidence > 0.9
        if boundary:
            accepted[-boundary:] = confidence[-boundary:] >= 0.95
        positions = np.flatnonzero(available & accepted)
        if not positions.size:
            if not available.any():
                raise RuntimeError("No finite confidence for the remaining masks")
            positions = np.array([np.where(available, confidence, -np.inf).argmax()])
        selected = torch.as_tensor(positions, device=ids.device)
        tokens[0, start + selected] = predictions[selected]

        remaining = torch.where(tokens[0, prompt:] == mask_id)[0]
        if not remaining.numel():
            return tokens[:, prompt:]
        after = tokens[0, start:end].eq(mask_id).cpu().numpy()
        offset = logical - cursor
        low = np.flatnonzero((after & np.isfinite(confidence) & (confidence <= 0.9))[offset:])
        logical = cursor + (offset + int(low[0]) if len(low) else len(after))
        if (step + 1) % 4 == 0:
            offset = logical - cursor
            profile = (masked if dream else after)[offset:]
            distances = np.flatnonzero(profile)
            horizon = fit_horizon(distances, confidence[offset:][profile], minimum, maximum, horizon, dream)
        cursor = int(remaining[0])
    raise RuntimeError("PACE exhausted the generation budget with unresolved masks")
