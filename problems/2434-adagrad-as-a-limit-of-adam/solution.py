import numpy as np


def adagrad_steps(grads, alpha):
    """Return the (T, d) array of AdaGrad updates."""
    grads = np.array(grads)
    t,d = grads.shape
    u=[]
    for i in range(t):
        g_sq_sum = np.sum(grads[:i+1] ** 2, axis=0)
        step = np.where(g_sq_sum > 0, alpha * grads[i] / np.sqrt(g_sq_sum), 0.0)
        u.append(step)
    return np.array(u)



def adam_limit_steps(grads, alpha, beta2, bias_correction=True):
    """Return the (T, d) array of updates of Adam with beta1 = 0 and stepsize alpha / sqrt(t)."""
    grads = np.array(grads, dtype=float)
    T, d = grads.shape
    u = []
    vt = np.zeros(d, dtype=float)

    for i in range(T):
        step_num = i + 1
        vt = beta2 * vt + (1 - beta2) * (grads[i] ** 2)
        v_cap_t = vt / (1 - beta2 ** step_num) if bias_correction else vt

        denom = np.sqrt(step_num * v_cap_t)
        update = np.divide(
            alpha * grads[i],
            denom,
            out=np.zeros(d, dtype=float),
            where=denom != 0
        )
        u.append(update)

    return np.array(u)

