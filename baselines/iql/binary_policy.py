import functools
from typing import Optional, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from tensorflow_probability.substrates import jax as tfp

from common import MLP, Params, PRNGKey, default_init

tfd = tfp.distributions


class BernoulliPolicy(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    dropout_rate: Optional[float] = None

    @nn.compact
    def __call__(self,
                 observations: jnp.ndarray,
                 temperature: float = 1.0,
                 training: bool = False) -> tfd.Distribution:
        outputs = MLP(self.hidden_dims,
                      activate_final=True,
                      dropout_rate=self.dropout_rate)(observations,
                                                      training=training)
        logits = nn.Dense(self.action_dim, kernel_init=default_init(1e-2))(outputs)

        safe_temperature = jnp.maximum(temperature, 1e-6)
        base_dist = tfd.Bernoulli(logits=logits / safe_temperature,
                                  dtype=jnp.float32)
        return tfd.Independent(base_dist, reinterpreted_batch_ndims=1)


@functools.partial(jax.jit, static_argnames=('actor_def', ))
def _sample_actions(rng: PRNGKey,
                    actor_def: nn.Module,
                    actor_params: Params,
                    observations: np.ndarray,
                    temperature: float = 1.0) -> Tuple[PRNGKey, jnp.ndarray]:
    dist = actor_def.apply({'params': actor_params}, observations, temperature)
    rng, key = jax.random.split(rng)
    return rng, dist.sample(seed=key)


@functools.partial(jax.jit, static_argnames=('actor_def', ))
def _greedy_actions(actor_def: nn.Module,
                    actor_params: Params,
                    observations: np.ndarray) -> jnp.ndarray:
    dist = actor_def.apply({'params': actor_params}, observations, temperature=1.0)
    return dist.mode()


def sample_actions(rng: PRNGKey,
                   actor_def: nn.Module,
                   actor_params: Params,
                   observations: np.ndarray,
                   temperature: float = 1.0) -> Tuple[PRNGKey, jnp.ndarray]:
    if temperature == 0.0:
        return rng, _greedy_actions(actor_def, actor_params, observations)
    return _sample_actions(rng, actor_def, actor_params, observations,
                           temperature)
