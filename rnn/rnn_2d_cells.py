import jax
import jax.numpy as jnp
from flax import linen as nn

class GRU_2D_tens(nn.Module):

    nh: int 
    K: int 

    _dtype = jnp.float32

    def setup(self):

        self.T = self.param("T",
                             jax.nn.initializers.glorot_uniform(),
                             shape=(2*self.K, self.nh, 2*self.nh))
        
        self.Tg = self.param("Tg",
                             jax.nn.initializers.glorot_uniform(),
                             shape=(2*self.K, self.nh, 2*self.nh))
        
        self.Wmerge = self.param("W_merge",
                                 jax.nn.initializers.glorot_uniform(),
                                 shape=(2*self.nh, self.nh))
        
        self.b = self.param("b",
                            nn.initializers.zeros,
                            shape=(self.nh))
        
        self.bg = self.param("bg",
                            nn.initializers.zeros,
                            shape=(self.nh))
        
    def __call__(self, hidden_states, inputs):

        if isinstance(hidden_states, tuple):
            x = jnp.concatenate(hidden_states, axis=-1)
        else:
            x = hidden_states

        if isinstance(inputs, tuple):
            y = jnp.concatenate(inputs, axis=-1)
        else:
            y = inputs

        yT = jnp.einsum('ij, jkl -> ikl', y, self.T)
        yTx = jnp.einsum('ikl, il -> ik', yT, x)

        u = nn.sigmoid(yTx + self.b)

        yTg = jnp.einsum('ij, jkl -> ikl', y, self.Tg)
        yTgx = jnp.einsum('ikl, il -> ik', yTg, x)

        h_tilde = nn.tanh(yTgx + self.bg)
        h_merge = jnp.einsum('ij, jk -> ik', x, self.Wmerge)

        new_hidden_state = jax.vmap(lambda x,y: x*y)(u, h_tilde) + jax.vmap(lambda x,y: x*y)((1. - u), h_merge)
        
        return new_hidden_state, new_hidden_state
