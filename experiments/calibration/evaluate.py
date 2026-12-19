"""Batched NumPy forward execution of the unchanged native PC-QAOA circuit."""
import numpy as np
from .schedules import angles


def states(sim,specs,depth,normalization):
    schedule=np.stack([angles(s,depth,normalization[s['normalization']]) for s in specs])
    vector=np.repeat(sim.initial[None,:],len(specs),axis=0)
    gaps=np.array([s['grover_gap'] for s in specs])
    for layer in range(depth):
        gamma,beta=schedule[:,layer,0],schedule[:,layer,1]
        vector*=np.exp(-.5j*gamma[:,None]*sim.phase_energy[None,:])
        for op in sim.operations:
            if op[0]=='grover':
                _,local,axes,undo=op
                view=vector.reshape((len(specs),)+((2,)*sim.n)).transpose((0,)+tuple(a+1 for a in axes)).reshape(len(specs),len(local),-1)
                projection=local[None,:,None]*np.einsum('l,blm->bm',local.conj(),view)[:,None,:]
                projected=projection.reshape((len(specs),)+((2,)*sim.n)).transpose((0,)+tuple(a+1 for a in undo)).reshape(vector.shape)
                vector+=(np.exp(1j*beta*gaps)-1)[:,None]*projected
            else:
                # Native RX(-2b) and IsingXY(2b) both give +i sin(b) on
                # their corresponding two-state subspaces.
                _,low,high=op
                c=np.cos(beta)[:,None];s=1j*np.sin(beta)[:,None]
                a=vector[:,low].copy();b=vector[:,high].copy()
                vector[:,low]=c*a+s*b;vector[:,high]=s*a+c*b
    return vector


def evaluate(sim,specs,depth,normalization,instance):
    state=states(sim,specs,depth,normalization)
    probabilities=(abs(state)**2).reshape(len(specs),1<<sim.model.n_x,-1).sum(axis=2)
    norm=probabilities.sum(axis=1)
    if not np.allclose(norm,1,atol=1e-9):raise ValueError('State normalization drift')
    probabilities/=norm[:,None]
    feasible=np.asarray(instance['feasible_mask'],bool)
    optimal=np.asarray(instance['optimal_indices'],int)
    values=np.asarray(instance['objective_values'],float)
    output=[]
    from experiments.gate_budget.studies import metrics,seed_for
    for spec,p in zip(specs,probabilities):
        exact=metrics(p,instance)
        counts=np.random.default_rng(seed_for(19,instance['id'],depth)).multinomial(10000,p)
        sampled=metrics(counts/10000,instance)
        output.append(dict(strategy=spec['id'],**{f'exact_{k}':v for k,v in exact.items()},
                           **sampled,expected_penalized_energy=float((abs(state[len(output)])**2)@sim.energy),
                           norm_error=float(abs(norm[len(output)]-1))))
    return output
