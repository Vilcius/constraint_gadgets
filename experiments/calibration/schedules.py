"""Linear schedules with calibrated amplitudes, normalization, and depth scaling."""
import hashlib,json
import numpy as np


def identify(spec):
    return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]


def normalizers(sim):
    entries=[(word,float(np.real(value))) for word,value in sim.model.problem_ham.pauli_rep.items() if word]
    weights=np.array([abs(v) for _,v in entries])
    maximum=float(weights.max()) if len(weights) else 1.
    pairs=[abs(v) for w,v in entries if len(w)==2]
    linear=[abs(v) for w,v in entries if len(w)==1]
    local=np.zeros(sim.n)
    for word,value in entries:
        for wire in word:local[wire]+=abs(value)
    p=abs(sim.initial)**2;e=sim.phase_energy
    mean=float(p@e)
    values=dict(max_all=maximum,max_pair=max(pairs,default=maximum),
                max_linear=max(linear,default=maximum),rms=float(np.linalg.norm(weights)),
                local_l1=float(local.max()),mean_abs=float(weights.mean()) if len(weights) else 1.,
                initial_std=float(np.sqrt(max(0,p@((e-mean)**2)))),
                spectral_half_range=float(np.ptp(e)/2))
    return {k:v if np.isfinite(v) and v>1e-12 else maximum for k,v in values.items()}


def angles(spec,depth,scale):
    l=np.arange(1,depth+1,dtype=float)
    x=l/depth;y=1-(l-1)/depth
    if spec.get('shape','linear') != 'linear':
        raise ValueError('Public calibration accepts linear schedules only')
    cooling=min(1.,(spec['depth_pivot']/depth)**spec['depth_power'])
    return np.column_stack((2*spec['gamma']*cooling*x/scale,spec['beta']*cooling*y))
