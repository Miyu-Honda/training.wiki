"""
    TODO: SPX husrt param estimated by Rescaled Range Analysis is abount 0.6
        Deep Signature model can estimate hurst of fbm
        Try estimating husrt using DeepSigNet, and decomposing SPX paths into trend and noise elements
"""
import numpy as np

def fbm_generator(batch_size, ts, dt=1e-1, hurst=0.6, method='daviesharte'):
    steps = int(ts[-1]/dt)
    fbm = FBM(n=steps, hurst=hurst, length=int(ts[-1]), method=method)
    fgn = []
    i = 0
    while i<batch_size:
        fgn.append(fbm.fgn())
        i += 1
    
    return torch.from_numpy(np.array(fgn).astype(np.float32)).clone().unsqueeze(0).transpose(0,2)


def tuple_of_tensors_to_tensor(tuple_of_tensors):
    return  torch.stack(list(tuple_of_tensors), dim=0)

def fsdeint(func1, func2, fgn, x0, ts, dt=1e-3, interpolation='linear'):
    steps = int(ts[-1]/dt)
    t = torch.linspace(0., int(ts[-1]), steps)
    ys = torch.empty(0)
    ys = torch.cat([ys,x0.unsqueeze(0)],dim=0)
    idx = 0
    L = t.numel()-1  
    
    while idx<L:
        y1 = step(func1, func2, t[idx], ys[idx], dt, fgn[idx])
        ys = torch.cat([ys, y1.unsqueeze(0)],dim=0)
        idx += 1
    ys = ys.transpose(0, 1)
    t = t.unsqueeze(0).unsqueeze(-1).expand(ys.size(0), t.size(0), 1)
    if interpolation == 'cubic':
        Y = torchcde.CubicSpline(torch.cat([t,ys], dim=2))
    elif interpolation == 'linear':
        Y = torchcde.LinearInterpolation(torch.cat([t,ys],dim=2))
    else:
        raise ValueError("Only 'linear' and 'cubic' interpolation methods are implemented.")
    # TODO: rewrite using as_strided
    result = torch.unbind(Y.evaluate(ts/dt), dim=2)[1].unsqueeze(-1).view(ys.size(0), ts.numel(), 1).contiguous()
    return result
"""
    TODO: on the adjoint method, y0 replaced d_θX0. in the euler scheme, f,g inputs y0 replaced original generated fsde paths X_t.
    reduce the graph zerograd how to ?
"""
from copy import deepcopy

def step(func1, func2, t0, y0, dt, dw):
    f = func1(t0, y0)
    g = func2(t0, y0)
    # print(y0)
    # print(f)
    # print(g)
    # print(dw)
    y1 = y0 + f * dt + g * dw
    return y1

def step_adjoint(func1, func2, t0, y0_drift, y0_diffusion, dt, dw, x0, drift_params: list, diffusion_params: list):
    grads_drift = []
    grads_diffusion = []

    # x0_ = tuple_of_tensors_to_tensor(x0)
    x0 = x0.detach()
    # print("f and g ok")
    with torch.enable_grad():
        # _x0 = x0_.detach().requires_grad_(True)
        f = func1(t0, x0)
        # print(f)
    # g = func2(t0, y0)
        """define coefficients for adjoint fsde"""
        for param in drift_params:
            tmp = []
            for i in range(f.size(0)):
                tmp.append(torch.autograd.grad(f[i],param, retain_graph = True, allow_unused=True)[0])
            grads_drift.append(torch.stack(tmp))
        # print("drift ok")
        # print(grads_drift)
        # print(grads_drift)
        # print("diffusion grad start")
    
    x0 = x0.detach()
    with torch.enable_grad():
        g = func2(t0, x0)
        # print(g)
        for param in diffusion_params:
            # print(param)
            tmp_= []
            for i in range(g.size(0)):
                # print(torch.autograd.grad(g[i],param, retain_graph = True, allow_unused=True))
                tmp_.append(torch.autograd.grad(g[i],param, retain_graph = True, allow_unused=True)[0])
            grads_diffusion.append(torch.stack(tmp))
        # print("stack ok")
        # print("diffusion ok")
    # print(grads_drift)

    # print("if this?")
    # print(grads_diffusion)
    
    with torch.no_grad():
        h = 1e-3
        x0 = x0.detach()
        f = func1(t0, x0)
        g = func2(t0, x0)
        f_ = func1(t0, x0 + h)
        g_ = func2(t0, x0 + h)
        grads_xdrift = (f_ - f)/h
        grads_xdiffusion = (g_ - g)/h

    # grads_xdrift = torch_central_difference(func, t0, x0_)
    # print(grads_xdiffusion.size())
    # print(grads_xdrift)
    # print("solve")
    """solve adjoint fsde"""
    out_drift = []
    out_diffusion = []
    # print("last euler")
    # print(len(grads_drift))
    # print(grads_drift[0].size())
    with torch.no_grad():
        for y0, grad in zip(y0_drift, grads_drift):#paramごとの計算
            # print(y0.size())
            # print(grad.size())
            
            _grads_xdrift = grads_xdrift.repeat(1, y0.size(1))
            # print(grads_xdrift_.size())
            _grads_xdiffusion = grads_xdiffusion.repeat(1, y0.size(1))
            _dw = dw.repeat(1, y0.size(1))

            Ly = len(y0.size())
            # Lxf = len(_grads_xdrift.size())
            # Lxg = len(_grads_xdiffusion.size())
            # Lwf = len(grad.size())
            # Lw = len(_dw.size())

            if Ly < len(_grads_xdrift.size()):
                while Ly != len(_grads_xdrift.size()):
                    _grads_xdrift = _grads_xdrift.squeeze(-1)
            elif Ly > len(_grads_xdrift.size()):
                while Ly != len(_grads_xdrift.size()):
                    _grads_xdrift = _grads_xdrift.unsqueeze(-1)

            if Ly < len(_grads_xdiffusion.size()):
                while Ly != len(_grads_xdiffusion.size()):
                    _grads_xdiffusion = _grads_xdiffusion.squeeze(-1)
            elif Ly > len(_grads_xdiffusion.size()):
                while Ly != len(_grads_xdiffusion.size()):
                    _grads_xdiffusion = _grads_xdiffusion.unsqueeze(-1)

            if Ly < len(grad.size()):
                while Ly != len(grad.size()):
                    grad = grad.squeeze(-1)
            elif Ly > len(grad.size()):
                while Ly != len(grad.size()):
                    grad = grad.unsqueeze(-1)

            if Ly < len(_dw.size()):
                while Ly != len(_dw.size()):
                    _dw = _dw.squeeze(-1)
            elif Ly > len(_dw.size()):
                while Ly != len(_dw.size()):
                    _dw = _dw.unsqueeze(-1)

            # print(y0.size())
            # print(_grads_xdiffusion.size())
            # print(_dw.size())
            tmp = y0 +(grad+_grads_xdrift*y0) * dt + _grads_xdiffusion*y0 * _dw
            # print(tmp)
            out_drift.append(tmp)
        for y0, grad in zip(y0_diffusion, grads_diffusion):
            # print(y0.size())
            # print(grad.size())
            # print(grads_xdiffusion.size())
            # print(grads_xdrift.size())
            # print(grads_drift.size())
            # if y0.size()
            _grads_xdrift = grads_xdrift.repeat(1, y0.size(1))
            # print(grads_xdrift_.size())
            _grads_xdiffusion = grads_xdiffusion.repeat(1, y0.size(1))
            _dw = dw.repeat(1, y0.size(1))

            Ly = len(y0.size())
            # Lxf = len(_grads_xdrift.size())
            # Lxg = len(_grads_xdiffusion.size())
            # Lwf = len(grad.size())
            # Lw = len(_dw.size())

            if Ly < len(_grads_xdrift.size()):
                while Ly != len(_grads_xdrift.size()):
                    _grads_xdrift = _grads_xdrift.squeeze(-1)
            elif Ly > len(_grads_xdrift.size()):
                while Ly != len(_grads_xdrift.size()):
                    _grads_xdrift = _grads_xdrift.unsqueeze(-1)

            if Ly < len(_grads_xdiffusion.size()):
                while Ly != len(_grads_xdiffusion.size()):
                    _grads_xdiffusion = _grads_xdiffusion.squeeze(-1)
            elif Ly > len(_grads_xdiffusion.size()):
                while Ly != len(_grads_xdiffusion.size()):
                    _grads_xdiffusion = _grads_xdiffusion.unsqueeze(-1)

            if Ly < len(grad.size()):
                while Ly != len(grad.size()):
                    grad = grad.squeeze(-1)
            elif Ly > len(grad.size()):
                while Ly != len(grad.size()):
                    grad = grad.unsqueeze(-1)

            if Ly < len(_dw.size()):
                while Ly != len(_dw.size()):
                    _dw = _dw.squeeze(-1)
            elif Ly > len(_dw.size()):
                while Ly != len(_dw.size()):
                    _dw = _dw.unsqueeze(-1)

            # grads_xdrift_ = grads_xdrift.unsqueeze(-1).repeat(1, y0.size(1), 1)
            # grads_xdiffusion_ = grads_xdiffusion.unsqueeze(-1).repeat(1, y0.size(1), 1)
            # dw_ = dw.repeat(1, y0.size(1), 1).unsqueeze(-1)
            tmp = y0 +_grads_xdrift*y0 * dt + (grad+_grads_xdiffusion*y0) * _dw
            out_diffusion.append(tmp)

    # with torch.no_grad():
    #     out_drift = torch.tensor(out_drift)
    #     out_diffusion = torch.tensor(out_diffusion)
    
    return out_drift, out_diffusion
    
def torch_central_difference(func, t0, x0, h=1e-3):
    return (func(t0, x0 + h) - func(t0, x0 - h)) / h

class _fSdeintAdjointMethod(torch.autograd.Function):

    @staticmethod
    def forward(ctx, func1, func2, ts, dt, fgn, x0, len_drift_param, len_diffusion_param, *adjoint_params):
        ctx.func1 = func1
        ctx.func2 = func2
        ctx.dt = dt
        ctx.fgn = fgn
        # print("custom forward")
        # print(adjoint_params)
        x0 = x0.detach()
        # print(len_drift_param)
        # print(len_diffusion_param)
        
        with torch.no_grad():
            ys = fsdeint(func1 = func1, func2 = func2, fgn = fgn, x0 = x0, ts = ts, dt = dt)
            
            ctx.save_for_backward(ys, ts, x0)
        ctx.drift_params = [param for param in list(adjoint_params)[:len_drift_param]]
        # print(ctx.drift_params)
        ctx.diffusion_params = [param for param in list(adjoint_params)[len_drift_param:len_drift_param+len_diffusion_param]]
        
        return ys
    
    
    @staticmethod
    def backward(ctx, grad_ys):
        print("custom backward")
        ys, ts, x0 = ctx.saved_tensors
        func1 = ctx.func1
        func2 = ctx.func2
        dt = ctx.dt
        fgn = ctx.fgn

        drift_params = ctx.drift_params
        diffusion_params = ctx.diffusion_params
        # print(len(drift_params))
        # print(len(diffusion_params))
        # print(drift_params)
        # print(drift_params)

        steps = int(ts[-1]/dt)
        t = torch.linspace(0., int(ts[-1]), steps) #dt *10したら計算変わる
        ys_initial = []
        ys_drift = []
        ys_diffusion = []

        idx = 0
        L = ts.numel()-1
        
        """
            corresponding to adjoint fsdeint
            Notice that outputs are non-projected time series, because of using ODE solvers
        """
        # init_models.zero_grad()
        # x0.backward(retain_graph=True)
        # print("initial_state settings")
        tmp_drift = []
        tmp_diffusion = []

        ys = ys.detach().transpose(0,1)
        # print(ys.size())
        # print(drift_params)
        
        for param in drift_params:
            tmp = []
            for i in range(grad_ys.size(0)):
                grad_param = torch.Tensor(param.size())*0
                tmp.append(grad_param)
            tmp_drift.append(torch.stack(tmp))
        ys_drift.append(tmp_drift)
        for param in diffusion_params:
            tmp = []
            for i in range(grad_ys.size(0)):
                grad_param = torch.Tensor(param.size())*0
                tmp.append(grad_param)
            tmp_diffusion.append(torch.stack(tmp))
        ys_diffusion.append(tmp_diffusion)

        # print(ts.size())
        # print(fgn.size())
        # print(L)
        while idx<L:
            out_drift, out_diffusion = step_adjoint(func1 = func1, func2 = func2, t0 = t[0], y0_drift = ys_drift[idx], y0_diffusion = ys_diffusion[idx], dt = dt*10, dw = fgn[idx*10], x0 = ys[idx], drift_params = drift_params,diffusion_params = diffusion_params)
            ys_drift.append(out_drift)
            ys_diffusion.append(out_diffusion)
            # print(idx)
            idx += 1
        
        zs_drift = [list(x) for x in zip(*ys_drift)]
        zs_diffusion = [list(x) for x in zip(*ys_diffusion)]
        # print(len(zs_drift))
        grad_drift = []
        grad_diffusion = []
        grad_ys = grad_ys.detach().transpose(0,1)
        for param_grads in zs_drift:
            # print(grad_ys*param_grads*dt)
            # print(grad_ys*param_grads*dt.size())
            grad_ys_ = grad_ys
            param_grads = torch.stack(param_grads)
            if(len(grad_ys_.size()) < len(param_grads.size())):
                # grad_ys = grad_ys.unsqueeze(-1)
                # grad_ys = grad_ys.repeat(1, param_grads.size(2))
                while len(grad_ys_.size()) != len(param_grads.size()):
                    grad_ys_ = grad_ys.unsqueeze(-1)
            # print(grad_ys_.size())
            # print(param_grads.size())
            
            grad_drift.append(torch.sum(grad_ys_*param_grads*dt, 0, keepdim=False))
        for param_grads in zs_diffusion:
            grad_ys_ = grad_ys
            param_grads = torch.stack(param_grads)
            if(len(grad_ys_.size()) < len(param_grads.size())):
                # grad_ys = grad_ys.unsqueeze(-1)
                # grad_ys = grad_ys.repeat(1, param_grads.size(2))
                while len(grad_ys_.size()) != len(param_grads.size()):
                    grad_ys_ = grad_ys.unsqueeze(-1)
                
            grad_diffusion.append(torch.sum(grad_ys_*param_grads*dt, 0, keepdim = False))
        # print(len(grad_drift))
        out = grad_drift + grad_diffusion
        
        # print(len(out))
        return None, None, None, None, None, None, None, None, *out


def fsdeint_adjoint(func1, func2, ts, dt, fgn, x0, len_drift_param, len_diffusion_param, *adjoint_params):
    #  func1, func2, ts, dt, fgn, x0, len_drift_param, len_diffusion_param, adjoint_params
    ys = _fSdeintAdjointMethod.apply(func1, func2, ts, dt, fgn, x0, len_drift_param, len_diffusion_param, *adjoint_params)
    return ys


class GeneratorFunc(torch.nn.Module):
    def __init__(self, data_size, noise_size, hidden_size, mlp_size, num_layers):
        super().__init__()
        self._noise_size = noise_size
        self._hidden_size = hidden_size

        self._drift = MLP(data_size, data_size, mlp_size, num_layers, tanh=True)
        self._diffusion = MLP(data_size, data_size, mlp_size, num_layers, tanh=True)

    def f(self, t, x):
        # t has shape ()
        # x has shape (batch_size, hidden_size)
        # t = t.expand(x.size(0), 1)
        # tx = torch.cat([t, x], dim=1)
        return self._drift(x) #.view(x.size(0), self._hidden_size, self._noise_size)

    def g(self, t, x):
        # t has shape ()
        # x has shape (batch_size, hidden_size)
        # t = t.expand(x.size(0), 1)
        # tx = torch.cat([t, x], dim=1)
        return self._diffusion(x) 

class Generator(torch.nn.Module):
    def __init__(self, 
                data_size, 
                initial_noise_size, 
                noise_size, 
                hidden_size, 
                mlp_size, 
                num_layers,
                ):
        super().__init__()
        self._initial_noise_size = initial_noise_size
        self._hidden_size = hidden_size

        self._func = GeneratorFunc(data_size, noise_size, hidden_size, mlp_size, num_layers)

    def forward(self, ts, batch_size):
        x0 = torch.rand(batch_size).unsqueeze(-1) * 0 + 1
        x0 = x0.requires_grad_(True)
        # print(x0.size())
        # ys = fsdeint_adjoint(func = self._func.f_and_g, ts = ts, dt = 1.0, fgn = fbm_generator(ts, 1.0), x0 = x0, init_params = self._initial.parameters(), drift_params  = self._func._drift.parameters(), diffusion_params = self._func._diffusion.parameters())
        f = self._func.f
        g = self._func.g
        # ys = fsdeint_adjoint(func1 = f, func2 = g, ts = ts, dt = 1.0, fgn = fbm_generator(batch_size, ts, 1.0), x0 = x0, len_drift_param = len(list(self._func._drift.parameters())), len_diffusion_param = len(list(self._func._drift.parameters())), *(tuple(self._func._drift.parameters()) + tuple(self._func._diffusion.parameters())))
        ys = fsdeint_adjoint(f, g, ts, 1.0, fbm_generator(batch_size, ts, 1e-1), x0, len(list(self._func._drift.parameters())), len(list(self._func._drift.parameters())), *(tuple(self._func._drift.parameters()) + tuple(self._func._diffusion.parameters())))
        # print("fsde_adjoint finished")
        # print(ys)
        # print(ys)
        ts = ts.unsqueeze(0).unsqueeze(-1).expand(batch_size, ts.size(0), 1)
  
        return torchcde.linear_interpolation_coeffs(torch.cat([ts, ys], dim=2))