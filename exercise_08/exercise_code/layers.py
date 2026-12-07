import numpy as np


       
def batchnorm_forward(x, gamma, beta, bn_param):
    """
    Forward pass for batch normalization.

    During training the sample mean and (uncorrected) sample variance are
    computed from minibatch statistics and used to normalize the incoming data.
    During training, we also keep an exponentially decaying running mean of the mean
    and variance of each feature, and these averages are used to normalize data
    at test-time.

    At each timestep we update the running averages for mean and variance using
    an exponential decay based on the momentum parameter:

    running_mean = momentum * running_mean + (1 - momentum) * sample_mean
    running_var = momentum * running_var + (1 - momentum) * sample_var

    Note that the batch normalization paper suggests a different test-time
    behavior: they compute sample mean and variance for each feature using a
    large number of training images rather than using a running average. For
    this implementation we have chosen to use running averages instead since
    they do not require an additional estimation step; the torch7 implementation
    of batch normalization also uses running averages.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift parameter of shape (D,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    mode = bn_param['mode']
    eps = bn_param.get('eps', 1e-5)
    momentum = bn_param.get('momentum', 0.9)

    N, D = x.shape
    running_mean = bn_param.get('running_mean', np.zeros(D, dtype=x.dtype))
    running_var = bn_param.get('running_var', np.zeros(D, dtype=x.dtype))
    out, cache = None, None
    if mode == 'train':
        sample_mean = np.mean(x, axis=0)

        x_minus_mean = x - sample_mean

        sq = x_minus_mean ** 2

        var = 1. / N * np.sum(sq, axis=0)

        sqrtvar = np.sqrt(var + eps)

        ivar = 1. / sqrtvar

        x_norm = x_minus_mean * ivar

        gammax = gamma * x_norm

        out = gammax + beta

        running_var = momentum * running_var + (1 - momentum) * var
        running_mean = momentum * running_mean + (1 - momentum) * sample_mean

        cache = (out, x_norm, beta, gamma, x_minus_mean, ivar, sqrtvar, var, eps)

    elif mode == 'test':

        x = (x - running_mean) / np.sqrt(running_var)
        out = x * gamma + beta

    else:
        raise ValueError('Invalid forward batchnorm mode "%s"' % mode)

    # Store the updated running means back into bn_param
    bn_param['running_mean'] = running_mean
    bn_param['running_var'] = running_var

    return out, cache


def batchnorm_backward(dout, cache):
    """
    Backward pass for batch normalization.

    For this implementation, you should write out a computation graph for
    batch normalization on paper and propagate gradients backward through
    intermediate nodes.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from batchnorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ########################################################################
    # TODO: Implement the backward pass for batch normalization.           #
    ########################################################################
    # --- 1. EXPLANATION ---------------------------------------------------
    # Backprop through the computation graph of batchnorm_forward, node by
    # node, in REVERSE order. Forward (per feature column, mean over N):
    #   mu    = mean(x)            xmu   = x - mu
    #   sq    = xmu**2             var   = mean(sq)
    #   sqrtv = sqrt(var + eps)    ivar  = 1 / sqrtv
    #   xhat  = xmu * ivar         out   = gamma * xhat + beta
    # Every node: local derivative * upstream gradient. Where a value is used
    # twice (xmu goes into sq AND xhat; x goes into xmu AND mu), the
    # gradients of both branches are ADDED.
    #
    # --- 2. PSEUDO CODE ---------------------------------------------------
    #   out, xhat, beta, gamma, xmu, ivar, sqrtv, var, eps = cache
    #   N = dout.shape[0]
    #   dbeta   = sum(dout, axis=0)
    #   dgamma  = sum(dout * xhat, axis=0)
    #   dxhat   = dout * gamma
    #   divar   = sum(dxhat * xmu, axis=0)
    #   dxmu1   = dxhat * ivar
    #   dsqrtv  = -1 / sqrtv**2 * divar
    #   dvar    = 0.5 / sqrt(var + eps) * dsqrtv
    #   dsq     = 1/N * ones((N, D)) * dvar          # broadcast back over N
    #   dxmu2   = 2 * xmu * dsq
    #   dx1     = dxmu1 + dxmu2
    #   dmu     = -sum(dx1, axis=0)
    #   dx2     = 1/N * ones((N, D)) * dmu
    #   dx      = dx1 + dx2
    #
    # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
    # - Unpack the cache in exactly the order batchnorm_forward stores it.
    # - Shapes: whenever the forward pass did a sum/mean over axis 0
    #   (D,) <- (N, D), the backward pass must sum over axis 0 again; whenever
    #   a (D,) vector was broadcast onto (N, D), the gradient is summed over
    #   axis 0. dgamma, dbeta are (D,), dx is (N, D).
    # - Draw the graph on paper first -- this is a classic exam question.
    # - Check: notebook gradient check should give relative errors ~1e-8.

    pass

    ########################################################################
    #                           END OF YOUR CODE                           #
    ########################################################################

    return dx, dgamma, dbeta


def batchnorm_backward_alt(dout, cache):
    """
    Alternative backward pass for batch normalization.

    For this implementation you should work out the derivatives for the batch
    normalization backward pass on paper and simplify as much as possible. You
    should be able to derive a simple expression for the backward pass.

    Note: This implementation should expect to receive the same cache variable
    as batchnorm_backward, but might not use all of the values in the cache.

    Inputs / outputs: Same as batchnorm_backward
    """
    dx, dgamma, dbeta = None, None, None

    ########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    #                                                                         #
    # After computing the gradient with respect to the centered inputs, you   #
    # should be able to compute gradients with respect to the inputs in a     #
    # single statement; our implementation fits on a single 80-character line.#
    ########################################################################
    # --- 1. EXPLANATION ---------------------------------------------------
    # Same gradients, but derived analytically and simplified. Writing
    # xhat = (x - mu) / sigma and dxhat = dout * gamma, all the branches
    # above collapse to:
    #   dx = (1 / N) * ivar * (N * dxhat - sum(dxhat) - xhat * sum(dxhat * xhat))
    #   (sums over axis 0)
    #
    # --- 2. PSEUDO CODE ---------------------------------------------------
    #   take xhat, gamma, ivar from cache;  N = dout.shape[0]
    #   dbeta  = sum(dout, axis=0)
    #   dgamma = sum(dout * xhat, axis=0)
    #   dxhat  = dout * gamma
    #   dx     = ivar / N * (N*dxhat - sum(dxhat, 0) - xhat*sum(dxhat*xhat, 0))
    #
    # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
    # - Optional of the optional. Result must match batchnorm_backward up to
    #   ~1e-10; the alt version is faster (no intermediate graph nodes).
    # - Try deriving it yourself: start from dL/dx_i = sum_j dL/dxhat_j *
    #   dxhat_j/dx_i and use dmu/dx_i = 1/N, dvar/dx_i = 2(x_i - mu)/N.

    pass

    ########################################################################
    #                           END OF YOUR CODE                           #
    ########################################################################

    return dx, dgamma, dbeta


def dropout_forward(x, dropout_param):
    """
    Performs the forward pass for (inverted) dropout.

    Inputs:
    - x: Input data, of any shape
    - dropout_param: A dictionary with the following keys:
      - p: Dropout parameter. We drop each neuron output with probability p.
      - mode: 'test' or 'train'. If the mode is train, then perform dropout;
        if the mode is test, then just return the input.
      - seed: Seed for the random number generator. Passing seed makes this
        function deterministic, which is needed for gradient checking but not in
        real networks.

    Outputs:
    - out: Array of the same shape as x.
    - cache: A tuple (dropout_param, mask). In training mode, mask is the dropout
      mask that was used to multiply the input; in test mode, mask is None.
    """
    p, mode = dropout_param['p'], dropout_param['mode']
    if 'seed' in dropout_param:
        np.random.seed(dropout_param['seed'])

    mask = None
    out = None

    if mode == 'train':
        ########################################################################
        # TODO: Implement the training phase forward pass for inverted dropout. #
        # Store the dropout mask in the mask variable.                          #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # Randomly switch off neurons during training. "Inverted" dropout scales
        # the kept neurons up by 1/p_keep already at TRAIN time, so the expected
        # value of each activation stays the same and test time needs no change.
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   mask = (np.random.rand(*x.shape) < p) / p     # p = keep probability
        #   out  = x * mask
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - Ambiguity: the docstring says "drop with probability p", the notebook
        #   text says "keep with probability p". The notebook test only prints
        #   values (no assert), so either works -- but be consistent:
        #     keep-prob p: fraction of zeros ~ 1 - p, scale 1/p
        #     drop-prob p: fraction of zeros ~ p,     scale 1/(1-p)
        #   Sanity check in the notebook: mean of train output ~ mean of input.
        # - Store the SCALED mask (including /p), so the backward pass is just a
        #   multiplication by mask.
        # - Use np.random.rand (uniform [0,1)), not randn (normal).

        pass

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################
    elif mode == 'test':
        ########################################################################
        # TODO: Implement the test phase forward pass for inverted dropout.    #
        ########################################################################
        # --- 1. EXPLANATION / 2. PSEUDO CODE ----------------------------------
        # Inverted dropout -> nothing to do at test time:  out = x
        # --- 3. WATCH OUT -----------------------------------------------------
        # - No scaling here (that's the point of "inverted"); mask stays None.

        pass

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################

    cache = (dropout_param, mask)
    out = out.astype(x.dtype, copy=False)

    return out, cache


def dropout_backward(dout, cache):
    """
    Perform the backward pass for (inverted) dropout.

    Inputs:
    - dout: Upstream derivatives, of any shape
    - cache: (dropout_param, mask) from dropout_forward.
    """
    dropout_param, mask = cache
    mode = dropout_param['mode']

    dx = None
    if mode == 'train':
        ########################################################################
        # TODO: Implement the training phase backward pass for inverted dropout. #
        ########################################################################
        # --- 1. EXPLANATION ---------------------------------------------------
        # out = x * mask is element-wise, so d out / d x = mask. Neurons that
        # were dropped get zero gradient, kept ones get the upstream gradient
        # times the same scale factor.
        #
        # --- 2. PSEUDO CODE ---------------------------------------------------
        #   dx = dout * mask
        #
        # --- 3. WATCH OUT / OPTIMIZATION -------------------------------------
        # - Use the SAME mask as in the forward pass (from the cache), never
        #   sample a new one.

        pass

        ########################################################################
        #                           END OF YOUR CODE                           #
        ########################################################################
    elif mode == 'test':
        dx = dout
    return dx
