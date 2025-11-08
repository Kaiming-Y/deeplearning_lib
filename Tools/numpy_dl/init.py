import numpy as np

def _compute_fan_in_fan_out(shape):
    if len(shape) < 2:
        fan_in = fan_out = shape[0]
    elif len(shape) == 2:
        fan_in, fan_out = shape[0], shape[1]
    else:
        # conv: (out_channels, in_channels, kH, kW)
        receptive_field_size = np.prod(shape[2:])
        fan_in = shape[1] * receptive_field_size
        fan_out = shape[0] * receptive_field_size
    return fan_in, fan_out


def xavier_uniform(shape, gain=1.0, rng=None):
    if rng is None:
        rng = np.random
    fan_in, fan_out = _compute_fan_in_fan_out(shape)
    limit = gain * np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=shape)


def xavier_normal(shape, gain=1.0, rng=None):
    if rng is None:
        rng = np.random
    fan_in, fan_out = _compute_fan_in_fan_out(shape)
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    return rng.normal(0.0, std, size=shape)


def he_normal(shape, rng=None):
    if rng is None:
        rng = np.random
    fan_in, _ = _compute_fan_in_fan_out(shape)
    std = np.sqrt(2.0 / fan_in)
    return rng.normal(0.0, std, size=shape)


def he_uniform(shape, rng=None):
    if rng is None:
        rng = np.random
    fan_in, _ = _compute_fan_in_fan_out(shape)
    limit = np.sqrt(6.0 / fan_in)
    return rng.uniform(-limit, limit, size=shape)