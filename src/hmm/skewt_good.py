import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, psi
import plotly.graph_objects as go
from types import MappingProxyType
import itertools

class Skewts:
    """A collection of Skewt distributions

    Parameters:
        nc (int): Number of component distributions
        a (array-like, optional): [a_h1, a_h2, ...]
        b (array-like, optional): [b_h1, b_h2, ...]
        loc (array-like, optional): [loc_h1, loc_h2, ...]
        scale (array-like, optional): [scale_h1, scale_h2, ...]

    """

    def __init__(self, nc, a=None, b=None, loc=None, scale=None):
        """Initialize with number of components and optional parameters"""
        self.nc = nc
        self._a = None
        self._b = None
        self.X = None

        if a is not None and b is not None:
            self.a, self.b = a, b
        if loc is not None:
            self.loc = np.array(loc)
        if scale is not None:
            self.scale = np.array(scale)
        self.converters_ = {}

    @property
    def a(self):
        return self._a

    @a.setter
    def a(self, value):
        val = np.ravel(np.array(value)).copy()
        if np.any((val<0)):
            raise ValueError("All a's must be +ve")
        if val.shape[0] != self.nc:
            raise ValueError("Number of a's must be equal to number of components")
        self._a = val

    @property
    def b(self):
        return self._b

    @b.setter
    def b(self, value):
        val = np.ravel(np.array(value)).copy()
        if np.any((val<0)):
            raise ValueError("All b's must be +ve")
        if val.shape[0] != self.nc:
            raise ValueError("Number of b's must be equal to number of components")
        self._b = val

    def params(self):
        """ Return all params of all nc distributions"""
        return MappingProxyType({'a': self.a, 'b': self.b, 'loc': self.loc, 'scale': self.scale})

    def init_params(self, X=None, method="random", init = "abls", tied="", random_state=None, a_max=10, b_max=10, special=0):
        """Initialize parameters using specified method

        Args:
            X: Input data (degrees)
            method: "random" or "powerlaw" or "odor_clustering"
            random_state: Random seed for reproducibility
        """
        print("before ", a_max, b_max)
        if isinstance(special, dict) and {'a', 'b'} <= special.keys(): # if special bounds are provided
            a_max = special['a'].get('max', a_max)
            b_max = special['b'].get('max', a_max)
        print("after ", a_max, b_max)

        if 'a' in init and 'a' not in tied:
            if method['a'] == "random":
                self.a = random_state.uniform(0, a_max, size=self.nc)
            elif method['a'] == "powerlaw":
                pass
            elif method['a'] == "v_fwd_based": ### special initialisation specific to my project
                pass

        if 'b' in init and 'b' not in tied:
            if method['b'] == "random":
                self.b = random_state.uniform(0, b_max, size=self.nc)
            if method['b'] == "powerlaw":
                pass
            if method['b'] == "v_fwd_based":
                pass

        if 'a' in init and 'a' in tied:
            if method['a'] == "random":
                self.a = np.full(self.nc, random_state.uniform(0, a_max))
            elif method['a'] == "powerlaw":
                pass
            elif method['a'] == "v_fwd_based": ### special initialisation specific to my project
                pass

        if 'b' in init and 'b' in tied:
            if method['b'] == "random":
                self.b = np.full(self.nc, random_state.uniform(0, b_max))
            if method['b'] == "powerlaw":
                pass
            if method['b'] == "v_fwd_based":
                pass

        if 'l' in init:
            self.loc = np.zeros(self.nc)
        if 's' in init:
            self.scale = np.ones(self.nc)

    def peak(self):
        return (self.a - self.b) * np.sqrt((self.a + self.b) / ((2*self.a + 1)*(2*self.b + 1)))

    def log_pdf(self, X, a, b, loc, scale):
        """ Vectorized NumPy version of log Skew-t densities given (a, b, loc, scale) for array X
        """
        x = (X - loc) / scale
        term0 = x / np.sqrt(a + b + x * x)

        term1 = (a + 0.5) * np.log1p(term0)    # log1p(term0) = log(1 + term0) (more stable)
        term2 = (b + 0.5) * np.log1p(-term0)   # log1p(-term0) = log(1 - term0) (more stable)
        term3 = -(a + b - 1) * np.log(2)
        term4 = -0.5 * np.log(a + b)
        term5 = -(gammaln(a) + gammaln(b) - gammaln(a + b))
        term6 = - np.log(scale)                # dont forget to scale pdf

        return term1 + term2 + term3 + term4 + term5 + term6

    def pdf(self, X, a, b, loc, scale):
        return np.exp(self.log_pdf(X, a, b, loc, scale))

    def log_density_matrix(self, X):
        """ Compute densities all distributions [Matrix f_ih (n_samples x n_components)]
        """
        return self.log_pdf(X[:, None], self.a, self.b, self.loc, self.scale)

    def gradient_log_pdf(X, a, b, loc, scale, params="labs"):
        """
        Compute requested gradients of log Skew-t densities in vectorized NumPy.

        Parameters
        ----------
        X : array_like of shape (n,)
            Input data.
        a, b, loc, scale : float
            Skew-t distribution parameters.
        params : str
            Subset of 'l' (loc), 'a', 'b', 's' (scale) in desired order.

        Returns
        -------
        grads : ndarray of shape (n, len(params))
            Requested gradients in the order of `params`.
        """
        if not params:
            return np.empty((len(X), 0), dtype=np.float64)

        x = (X - loc) / scale
        y = a + b + x * x
        z = np.sqrt(y)

        # Common terms
        grads_list = []

        if 'a' in params or 'b' in params :
            term0 = x / z
            term1 = -((a + 0.5) * term0) / ((1 + term0) * y * 2)
            term2 = ((b + 0.5) * term0) / ((1 - term0) * y * 2)
            common_term = term1 + term2 - np.log(2) - 0.5 / (a + b) + psi(a + b)

        if 'l' in params or 's' in params :
            grad_x = ((a - b) * z - (a + b + 1) * x) / y
            grad_loc = -grad_x / scale

        for p in params:
            if p == 'a':
                grad = np.log1p(term0) + common_term - psi(a)
            elif p == 'b':
                grad = np.log1p(-term0) + common_term - psi(b)
            elif p == 'l':
                grad = grad_loc
            elif p == 's':
                grad = x * grad_loc - 1 / scale
            else:
                raise ValueError(f"Invalid param: {p}")
            grads_list.append(grad)

        return np.stack(grads_list, axis=1)

    def batched_grad_log_pdf(self, X, a, b, loc, scale, params="abls"):
        """
        Effeciently computes both log-pdf and its gradients of skew-t distribution

        Parameters
        ----------
        X : ndarray of shape (n,)
            Input data.
        a, b, loc, scale : float
            Skew-t distribution parameters
        params : str
            Subset of 'a', 'b', 'l'(loc), 's'(scale) in desired order

        Returns
        -------
        logpdf : ndarray of shape (n,)
            Log-pdf values.
        grads : ndarray of shape (n, len(params))
            Gradient values with columns in the order of `params`.
        """
        if not params:
            params = ""

        x = (X - loc) / scale
        x2 = x * x
        y = a + b + x2
        z = np.sqrt(y)
        term0 = x / z

        # -------- log-pdf terms (reuse wherever possible) --------
        term1 = (a + 0.5) * np.log1p(term0)
        term2 = (b + 0.5) * np.log1p(-term0)
        term3 = -(a + b - 1) * np.log(2)
        term4 = -0.5 * np.log(a + b)
        term5 = -(gammaln(a) + gammaln(b) - gammaln(a + b))
        term6 = -np.log(scale)

        log_pdf_vals = term1 + term2 + term3 + term4 + term5 + term6

        # -------- gradient terms --------
        grads_list = []

        if 'a' in params or 'b' in params:
            dterm1 = -((a + 0.5) * term0) / ((1 + term0) * y * 2)
            dterm2 = ((b + 0.5) * term0) / ((1 - term0) * y * 2)
            common_term = dterm1 + dterm2 - np.log(2) - 0.5 / (a + b) + psi(a + b)

        if 'l' in params or 's' in params:
            grad_x = ((a - b) * z - (a + b + 1) * x) / y
            grad_loc = -grad_x / scale

        for p in params:
            if p == 'a':
                grad = np.log1p(term0) + common_term - psi(a)
            elif p == 'b':
                grad = np.log1p(-term0) + common_term - psi(b)
            elif p == 'l':
                grad = grad_loc
            elif p == 's':
                grad = x * grad_loc - 1 / scale
            else:
                raise ValueError(f"Invalid param: {p}")
            grads_list.append(grad)

        grads = np.stack(grads_list, axis=1) if grads_list else np.empty((len(X), 0), dtype=np.float64)

        return log_pdf_vals, grads

    def gradient_log_density_matrix(self, X):
        return self.gradient_log_pdf(X[:, None], self.a, self.b, self.loc, self.scale)

    def batched_grad_log_density_matrix(self, X, a, b, loc, scale, params="abls"):
        """
        Given prameter arrays a (nc, )  b (nc, ) loc (nc, ) scale (nc, ) and X (n, )
        Return log-pdf and its gradiennt wrt a, b, loc, scale at the given points X for each state h
        """
        log_pdf_matrix, grads = self.batched_grad_log_pdf(X[:, None], a, b, loc, scale, params) # grads (i, 'abls', h)
        grads = grads.swapaxes(1, 2) # now grads.shape == (n, nc, len(params))                  # grads (i , h, 'abls')
        return log_pdf_matrix, grads

    def update_params(self, X, gamma, params="abls", tied ="", a_max=10, b_max=10, special = 0):
        """Update parameters in M-step of EM algorithm

        Input:
            X: (ns,) Input array
            gamma : gamma_ih matrix
            params : which parameters to update
            special : custom case to code yourself
        """
        print("\n--- Skew-t updates ---")

        if isinstance(special, dict) and {'a', 'b'} <= special.keys(): # if special bounds are provided
            a_max = special['a'].get('max', a_max)
            b_max = special['b'].get('max', a_max)

        self.gamma = gamma
        if not tied:    ### Statewise Objective Optimisation

            # iterating over every state's part function in the likelihood and maximizing them individually since they are variable separable
            for h in range(self.nc) :
                # freeze the non-varying arguments and also initialse varying arguments and their bounds
                obj_fun_h, converter_h, x0, bounds = self._prepare_objective_h(
                    params, h, X, a_max, b_max, special
                )
                #### Mininize OBJECTIVE #####
                res = minimize(
                    obj_fun_h,
                    x0,
                    bounds = bounds,
                    jac=True,
                    method = "L-BFGS-B"
                )

                print(f" State {h}: minimize success={res.success}, obj = {res.fun:.6g}")

                # Update parameters
                xopt = res.x
                new_vals  = converter_h(xopt)

                # write them back to your model
                self.a[h]     = new_vals['a']
                self.b[h]     = new_vals['b']
                self.loc[h]   = new_vals['loc']
                self.scale[h] = new_vals['scale']

        else :  ### Overall Summed Objective Optimisation

            # Build objective function for scipy based on tied and varying params (also their bounds and x0) (also the converter)
            obj_fun, converter, x0, bounds = self._prepare_summed_objective(
                params, tied, X, a_max, b_max, special
            )

            res = minimize(
                obj_fun,
                x0,
                jac=True,
                bounds=bounds,
                method="L-BFGS-B",
            )

            print(f"Success={res.success}\nfun = {res.fun:.6g}")

            # Update parameters
            xopt = res.x
            new_vals  = converter(xopt)

            # write them back to your model
            self.a     = new_vals['a']
            self.b     = new_vals['b']
            self.loc   = new_vals['loc']
            self.scale = new_vals['scale']

            self._print_new_parameters(new_vals, tied=True)

    def objective_function_h(self, a, b, loc, scale, X, h, params = "abls") :

        """
        State h's Objective funtion (and its gradient wrt params evaluated at h's params)
        This is the fucniton that is to be optimised in M-step
        obj = - sum_i (gamma_ih * log(f_ih)) , gradients = [grad__obj_ah, grad__obj_bh, grad__obj_loch, grad__obj_scaleh]

        Input -
        a,b,l,s are all floats
        h : state idx
        X : (ns,) input array
        params : which parameters need gradient
        Return -
        obj: (negative) objective function to minimise in M-step
        grad: ndarray( ,'abls') gradient of objective function wrt params
        """
        log_prob , grad_log_prob = self.batched_grad_log_pdf(X, a, b, loc, scale, params = params)
        return - (self.gamma[:, h] @ log_prob) , - (self.gamma[:, h] @ grad_log_prob)

    def summed_likelihood_function(self, a, b, loc, scale, X, params = "abls") :
        """
        Summed -ve Likelihood funtion (and its gradient wrt all demanded params (across all states = max size)) (negative because we are minimising loss = -likelihood)

        obj = - sum_h (sum_i (gamma_ih * log(f_ih)) ,
        gradients = [grad__objh1_a(h1), grad__obj_b(h1), grad__objh1_loc(h1), grad__objh1_scale(h1),
        """
        logf_ih, grad_ihp = self.batched_grad_log_density_matrix(X, a, b, loc, scale, params)  ### (i,h) , (i,h,'abls')
        return - np.sum(self.gamma * logf_ih), - np.sum(self.gamma[:,:,None] * grad_ihp, axis=0)

    ### Helper Funtions
    def _prepare_objective_h(self, params, h, X, a_max, b_max, special):
        """
        Prepares fixed and variable args for objective function
        and also initialises varying arguments and defines bounds.

        Special case for h=2: a=b constraint is enforced via reparametrization.
        A single variable representing the shared value is optimised; the converter
        maps it to both a and b, and the gradient is the sum d/da + d/db (chain rule).
        """
        # For state 2, enforce a=b by reparametrizing: optimise single var t, set a=b=t
        a_eq_b = (h == 2 and 'a' in params and 'b' in params)

        param_map = {
            'a': (self.a[h], (1e-5, a_max), 'a'),
            'b': (self.b[h], (1e-5, b_max), 'b'),
            'l': (self.loc[h], (-np.inf, np.inf), 'loc'),
            's': (self.scale[h], (1e-5, np.inf), 'scale'),
        }

        x0, bounds = [], []
        if a_eq_b:
            # Single shared variable for a and b; use a's current value as starting point
            x0.append(self.a[h])
            bounds.append((1e-5, min(a_max, b_max)))
            # Remaining params (l, s) added as usual
            for key in 'ls':
                if key in params:
                    val, bound, _ = param_map[key]
                    x0.append(val)
                    bounds.append(bound)
        else:
            for key in 'abls':
                if key in params:
                    val, bound, _ = param_map[key]
                    x0.append(val)
                    bounds.append(bound)

        def converter_h(x):
            args = {}
            if a_eq_b:
                # x[0] is the shared a=b value; remaining slots are l, s in order
                args['a'] = x[0]
                args['b'] = x[0]
                i = 1
                for key in 'ls':
                    _, _, name = param_map[key]
                    if key in params:
                        args[name] = x[i]
                        i += 1
                    else:
                        args[name] = getattr(self, name)[h]
            else:
                i = 0
                for key in 'abls':
                    _, _, name = param_map[key]
                    if key in params:
                        args[name] = x[i]
                        i += 1
                    else:
                        # Use current parameter value for frozen params
                        args[name] = getattr(self, name)[h]
            return args

        def obj_fun_h(x):
            args = converter_h(x)
            # Ensure all required arguments are passed
            required_args = {
                'a': args['a'],
                'b': args['b'],
                'loc': args['loc'],
                'scale': args['scale'],
                'X': X,
                'h': h,
                'params': params
            }
            loss, grad = self.objective_function_h(**required_args)
            # include L2 priors for a, b in the objective function if given in special
            if isinstance(special, dict) and 'a' in params and 'b' in params:
                a_prior, a_strength = special['a']['prior'], special['a']['strength']
                b_prior, b_strength = special['b']['prior'], special['b']['strength']
                da, db = args['a'] - a_prior, args['b'] - b_prior
                loss += a_strength*da**2 + b_strength*db**2
                
                # Use params_list to find the correct index dynamically
                params_list = [p for p in 'abls' if p in params]
                grad[params_list.index('a')] += 2*a_strength*da
                grad[params_list.index('b')] += 2*b_strength*db

            if a_eq_b:
                # Chain rule: dt = da + db since a=b=t -> sum the a and b gradient slots
                # grad layout from objective_function_h follows the order of `params` string
                params_list = [p for p in 'abls' if p in params]
                a_idx = params_list.index('a')
                b_idx = params_list.index('b')
                combined = grad[a_idx] + grad[b_idx]
                
                # Rebuild gradient with the single shared slot replacing both a and b slots
                ls_grads = [grad[params_list.index(p)] for p in 'ls' if p in params]
                grad = np.array([combined] + ls_grads)

            return loss, grad

        return obj_fun_h, converter_h, x0, bounds

    def _prepare_summed_objective(self, params, tied, X, a_max, b_max, special):
        """
        Use when you can't split the likelihood into a variable separable fashion, and need to optimise all of it together
        """
        case_id = self._get_case_id(params, tied)
        original_converter = self._converter_for_case(case_id)

        nc = self.nc
        key_to_attr = {'a':'a','b':'b','l':'loc','s':'scale'}
        bounds_map  = {
          'a': (1e-5, a_max), 'b': (1e-5, b_max),
          'l': (-np.inf, np.inf), 's': (1e-5, np.inf),
        }

        # Check if 'a' and 'b' are both being optimized so we can tie them for State 2
        tie_ab_s2 = ('a' in params and 'b' in params)

        x0_full, bounds_full = [], []
        keep_mask = []
        idx_map = {}
        idx = 0

        for key in 'abls':
            if key in params:
                attr = getattr(self, key_to_attr[key])
                if key in tied:
                    x0_full.append(attr[0])
                    bounds_full.append(bounds_map[key])
                    idx_map[(key, 0)] = idx
                    keep_mask.append(True)
                    idx += 1
                else:
                    for h in range(nc):
                        x0_full.append(attr[h])
                        bounds_full.append(bounds_map[key])
                        idx_map[(key, h)] = idx
                        
                        # HARDCODED LOGIC: Hide ONLY 'b' for State 2 from the optimizer
                        if tie_ab_s2 and h == 2 and key == 'b':
                            keep_mask.append(False)
                        else:
                            keep_mask.append(True)
                        idx += 1

        x0 = [x for i, x in enumerate(x0_full) if keep_mask[i]]
        bounds = [b for i, b in enumerate(bounds_full) if keep_mask[i]]

        def obj_fun(x_filt):
            x_full = np.zeros(len(x0_full))
            j = 0
            for i, keep in enumerate(keep_mask):
                if keep:
                    x_full[i] = x_filt[j]
                    j += 1

            # HARDCODED LOGIC: Tie b to a for State 2 
            if tie_ab_s2:
                if ('a', 2) in idx_map and ('b', 2) in idx_map:
                    x_full[idx_map[('b', 2)]] = x_full[idx_map[('a', 2)]]

            args = original_converter(x_full)
            loss, grads = self.summed_likelihood_function(**args, X=X, params=params)
            self.incorporate_priors(args, loss, grads, special, case_id)
            grad_full = self._flatten_gradient(grads, case_id)

            # Apply Chain Rule for tied a=b on State 2
            if tie_ab_s2:
                if ('a', 2) in idx_map and ('b', 2) in idx_map:
                    grad_full[idx_map[('a', 2)]] += grad_full[idx_map[('b', 2)]]

            grad_filt = [g for i, g in enumerate(grad_full) if keep_mask[i]]
            return loss, np.array(grad_filt)

        def proxy_converter(x_filt):
            x_full = np.zeros(len(x0_full))
            j = 0
            for i, keep in enumerate(keep_mask):
                if keep:
                    x_full[i] = x_filt[j]
                    j += 1
            if tie_ab_s2:
                if ('a', 2) in idx_map and ('b', 2) in idx_map:
                    x_full[idx_map[('b', 2)]] = x_full[idx_map[('a', 2)]]
            return original_converter(x_full)

        return obj_fun, proxy_converter, x0, bounds

    
    def _get_case_id(self, params, tied):
        """
        To keep record of which params are fixed and if not fixed, then which are tied and which are not tied
        Returns a 4-digit string over {0,1,2} for (a, b, loc, scale):
          0 = not in params,
          1 = in params & not tied,
          2 = in params & tied.
        """
        keys = ['a','b','l','s']   # l stands for loc, s for scale
        params_set = set(params or ())
        tied_set = set(tied  or ())

        code = []
        for k in keys:
            if k not in params_set:
                code.append('0')
            elif k in tied_set:
                code.append('2')
            else:
                code.append('1')
        return ''.join(code)

    def _converter_for_case(self, case_id):
        """
        Returns a function that maps x_flat -> {'a':array, 'b':array, ...}
        according to the 4-digit code in case_id.
        """
        digits = list(case_id)
        nc = self.nc

        def converter(x_flat):
            args = {}
            idx = 0
            for key, dig in zip(('a','b','loc','scale'), digits):
                if dig == '0':               # fixed param (constant)
                    args[key] = getattr(self, key).copy()
                elif dig == '1':             # state-dependent param (independent variables for each state)
                    args[key] = np.array(x_flat[idx:idx+nc])
                    idx += nc
                else:                        # dig == '2', tied param (same variable for each state)
                    args[key] = np.full(nc, x_flat[idx])
                    idx += 1
            return args

        return converter

    def _flatten_gradient(self, grads, case_id):
        # Flatten Gradient
        grad_list = []
        i = 0
        for dig in case_id:
            if dig == '0': # constant param, no gradient exist
                continue
            elif dig == '1': # state-dependent param (independent gradient for each state)
                grad_list += grads[:, i].tolist() # flatten all the gradients to a list and append all into grad_list
                i+=1
            else:  # dig == '2', tied param (sum gradients for each state)
                grad_list.append(np.sum(grads[:, i])) # append the sum of gradients across all states into grad_list
                i+=1
        return grad_list

    def incorporate_priors(self, args, loss, grads, special, case_id):
        # a, b must be in params
        if isinstance(special, dict) and case_id[0]!=0 and case_id[1]!=0:

            # if only a single number is provided for prior, we will assume same prior for every state i.e. for (h=1,2..nc) priors = (p,p,p...)
            broadcast = lambda x: np.full(self.nc, x) if np.isscalar(x) else np.asarray(x)

            for p, i, case in zip(['a', 'b'], [0, 1], case_id[:2]):
                if p not in special: continue

                tied_factor = self.nc if case == '2' else 1
                prior, coeff = broadcast(special[p]['prior']), broadcast(special[p]['strength'])**2 / 2
                if np.linalg.norm(coeff) < 1e-5 :
                    continue
                diff = args[p] - prior

                loss += np.sum(coeff * diff**2 - 0.5 * np.log(coeff/np.pi)) / tied_factor
                grads[:, i] += (2 * coeff * diff) / tied_factor

        return

    ################## PLOTTING FUNCTIONS ##################

    def plot_skewt_pdf(self, a, b, loc, scale):

        x = np.linspace(-15, 15, 1000)
        pdf_vals = self.pdf(x, a, b, loc, scale)
        trace = self._scatter_trace(x_vals, pdf_vals, 0)
        self._plot_scatter(trace)

    def plot_distbr(self, components = None, trace_only = False, n_points = 1000):
        """ Plot all/specified the distributions of the class
            component : None or int
        """
        if components is None:
            components = list(range(self.nc))
        elif isinstance(components, int):
            components = [components]
        elif not isinstance(components, list):
            raise TypeError("components must be an int or list of ints")

        trace_list = []
        x = np.linspace(-15, 15, n_points)
        pdf_vals = self.pdf(x[:, None], self.a, self.b, self.loc, self.scale)

        for h in components:
            trace_list.append(self._scatter_trace(x, pdf_vals[:, h], h, self.a[h], self.b[h], self.loc[h], self.scale[h]))

        if trace_only :
          return trace_list
        else :
          for trace in trace_list:
            self._plot_scatter(trace)

    def _scatter_trace(self, x_vals, pdf_vals, h, a=None, b=None, loc=None, scale=None):
        """
        return trace of the pdf, and stash the parameters in `meta`
        """
        return go.Scatter(
            x=x_vals,
            y=pdf_vals,
            mode='lines',
            name=f"State {h}",
            line=dict(width=2),
            meta=dict(a=a, b=b, loc=loc, scale=scale)
        )

    def _plot_scatter(self, scatter_trace):
        """
        Plot the scatter of skew-t PDF and annotate the (a,b,loc,scale) below.
        """
        # 1. Build the figure
        fig = go.Figure(scatter_trace)

        # 2. Tidy up the layout
        fig.update_layout(
            title="Skew-t Probability Density Function",
            xaxis=dict(title="x", zeroline=False),
            yaxis=dict(title="Density", zeroline=False),
            template="plotly_white",
            margin=dict(l=40, r=40, t=60, b=80)  # leave extra bottom margin
        )

        # 3. pull our params out of the trace.meta
        params = scatter_trace.meta
        a, b, loc, scale = params['a'], params['b'], params['loc'], params['scale']

        # 4. add a single annotation under the x-axis (paper coords)
        fig.add_annotation(
            xref='paper', yref='paper',
            x=0.5, y=-0.2,              # 0.5=middle, y=-0.2 a bit below the axis
            text=(
                f"a={a:.2f}, b={b:.2f}, "
                f"loc={loc:.2f}, scale={scale:.2f}"
            ),
            showarrow=False,
            font=dict(size=12),
        )

        # 5. Show it
        fig.show()

    def _print_new_parameters(self, new_vals, tied=False):
        """
        Pretty-print new_vals dict of arrays for a, b, loc, scale,
        rounding to 2 decimal places.
        """
        header = "   new parameters"
        # if tied:
        #     header += " (tied)"
        print(header + ":")
        for param in ('a','b','loc','scale'):
            arr = new_vals[param]
            # floatmode='fixed' + precision=2 ensures exactly 2 decimals
            s = np.array2string(arr,
                                precision=2,
                                separator=', ',
                                floatmode='fixed')
            print(f"    {param:<5}= {s}")
