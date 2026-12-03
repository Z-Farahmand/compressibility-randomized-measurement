import jax
import jax.numpy as jnp
from flax import linen as nn

from rnn_2d_cells import GRU_2D_tens
            
class GRNN_2D(nn.Module):

    nh:int
    K: int

    RNN: GRU_2D_tens

    _dtype = jnp.float32

    def setup(self):
        
        self.rnn = self.RNN(self.nh, self.K)
        
        self.dense = nn.Dense(
            self.K
        )

    def __call__(self, samples):

        num_samples, Nx, Ny = samples.shape

        hidden_states = jnp.zeros((Nx+1, Ny+1, num_samples, self.nh), dtype=self._dtype)
        inputs = jnp.zeros((Nx+1, Ny+1, num_samples, self.K), dtype=self._dtype)

        samples_one_hot = jnp.zeros((num_samples, Nx, Ny, self.K), dtype=self._dtype)
        cond_log_probs = jnp.zeros((num_samples, Nx, Ny, self.K), dtype=self._dtype)
        
        for ny in range(Ny):
            if ny%2==0:
                for nx in range(Nx):
                    h1 = hidden_states[nx-1][ny]
                    h2 = hidden_states[nx][ny-1]

                    i1 = inputs[nx-1][ny]
                    i2 = inputs[nx][ny-1]

                    x, new_hidden = self.rnn((h1, h2), (i1, i2))

                    hidden_states = hidden_states.at[nx, ny].set(new_hidden)
                    cond_log_probs = cond_log_probs.at[:, nx, ny].set(nn.log_softmax(self.dense(x), axis= -1))

                    inputs = inputs.at[nx, ny].set(jax.nn.one_hot(samples[:, nx, ny], num_classes=self.K))
                    samples_one_hot = samples_one_hot.at[:, nx, ny].set(inputs[nx, ny])
            else:
                for nx in range(Nx-1, -1, -1):
                    h1 = hidden_states[nx+1][ny]
                    h2 = hidden_states[nx][ny-1]

                    i1 = inputs[nx+1][ny]
                    i2 = inputs[nx][ny-1]

                    x, new_hidden = self.rnn((h1, h2), (i1, i2))

                    hidden_states = hidden_states.at[nx, ny].set(new_hidden)
                    cond_log_probs = cond_log_probs.at[:, nx, ny].set(nn.log_softmax(self.dense(x), axis= -1))

                    inputs = inputs.at[nx, ny].set(jax.nn.one_hot(samples[:, nx, ny], num_classes=self.K))
                    samples_one_hot = samples_one_hot.at[:, nx, ny].set(inputs[nx, ny])
            
        log_P = jnp.sum(cond_log_probs * samples_one_hot, axis=(1, 2, 3))

        return log_P
    
    def sample_and_logP(self, key, num_samples, Nx, Ny):

        samples = jnp.zeros((num_samples, Nx, Ny))

        hidden_states = jnp.zeros((Nx+1, Ny+1, num_samples, self.nh), dtype=self._dtype)
        inputs = jnp.zeros((Nx+1, Ny+1, num_samples, self.K), dtype=self._dtype)

        samples_one_hot = jnp.zeros((num_samples, Nx, Ny, self.K), dtype=self._dtype)
        cond_log_probs = jnp.zeros((num_samples, Nx, Ny, self.K), dtype=self._dtype)
    
        keys = jax.random.split(key, Nx*Ny) 

        for ny in range(Ny):
            if ny%2==0:
                for nx in range(Nx):
                    h1 = hidden_states[nx-1][ny]
                    h2 = hidden_states[nx][ny-1]

                    i1 = inputs[nx-1][ny]
                    i2 = inputs[nx][ny-1]

                    x, new_hidden = self.rnn((h1, h2), (i1, i2))

                    hidden_states = hidden_states.at[nx, ny].set(new_hidden)
                    cond_log_probs = cond_log_probs.at[:, nx, ny].set(nn.log_softmax(self.dense(x), axis= -1))

                    p = cond_log_probs[:, nx, ny]
                    samples = samples.at[:, nx, ny].set(jax.random.categorical(key=keys[ny*Nx + Nx], logits=p))
                    inputs = inputs.at[nx, ny].set(jax.nn.one_hot(samples[:, nx, ny], num_classes=self.K))
                    samples_one_hot = samples_one_hot.at[:, nx, ny].set(inputs[nx, ny])
            else:
                for nx in range(Nx-1, -1, -1):
                    h1 = hidden_states[nx+1][ny]
                    h2 = hidden_states[nx][ny-1]

                    i1 = inputs[nx+1][ny]
                    i2 = inputs[nx][ny-1]

                    x, new_hidden = self.rnn((h1, h2), (i1, i2))

                    hidden_states = hidden_states.at[nx, ny].set(new_hidden)
                    cond_log_probs = cond_log_probs.at[:, nx, ny].set(nn.log_softmax(self.dense(x), axis= -1))

                    p = cond_log_probs[:, nx, ny]
                    samples = samples.at[:, nx, ny].set(jax.random.categorical(key=keys[ny*Nx + Nx], logits=p))
                    inputs = inputs.at[nx, ny].set(jax.nn.one_hot(samples[:, nx, ny], num_classes=self.K))
                    samples_one_hot = samples_one_hot.at[:, nx, ny].set(inputs[nx, ny])

        log_P = jnp.sum(cond_log_probs * samples_one_hot, axis=(1, 2, 3))

        return samples, log_P


    def probability_dist(self, samples):


        num_samples, Nx, Ny = samples.shape

        hidden_states = jnp.zeros((Nx+1, Ny+1, num_samples, self.nh), dtype=self._dtype)
        inputs = jnp.zeros((Nx+1, Ny+1, num_samples, self.K), dtype=self._dtype)

        samples_one_hot = jnp.zeros((num_samples, Nx, Ny, self.K), dtype=self._dtype)
        probs = jnp.zeros((num_samples, Nx, Ny, self.K), dtype=self._dtype)

        for ny in range(Ny):
            if ny%2==0:
                for nx in range(Nx):
                    h1 = hidden_states[nx-1][ny]
                    h2 = hidden_states[nx][ny-1]

                    i1 = inputs[nx-1][ny]
                    i2 = inputs[nx][ny-1]

                    x, new_hidden = self.rnn((h1, h2), (i1, i2))

                    hidden_states = hidden_states.at[nx, ny].set(new_hidden)
                    probs = probs.at[:, nx, ny].set(nn.softmax(self.dense(x), axis= -1))


                    inputs = inputs.at[nx, ny].set(jax.nn.one_hot(samples[:, nx, ny], num_classes=self.K))
                    samples_one_hot = samples_one_hot.at[:, nx, ny].set(inputs[nx, ny])
            else:
                for nx in range(Nx-1, -1, -1):
                    h1 = hidden_states[nx+1][ny]
                    h2 = hidden_states[nx][ny-1]

                    i1 = inputs[nx+1][ny]
                    i2 = inputs[nx][ny-1]

                    x, new_hidden = self.rnn((h1, h2), (i1, i2))

                    hidden_states = hidden_states.at[nx, ny].set(new_hidden)
                    probs = probs.at[:, nx, ny].set(nn.softmax(self.dense(x), axis= -1))


                    inputs = inputs.at[nx, ny].set(jax.nn.one_hot(samples[:, nx, ny], num_classes=self.K))
                    samples_one_hot = samples_one_hot.at[:, nx, ny].set(inputs[nx, ny])
            
        
        return probs