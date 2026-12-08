"""Gravity solver validation: Barnes-Hut vs direct sum on a Plummer sphere."""
import numpy as np, cupy as cp, time, sys
sys.path.insert(0, '.')
from sfx.tree import Octree, direct_accel
from sfx.units import G

rng = np.random.default_rng(42)
N = 100_000
a = 1.0
M = 1000.0
# Plummer sphere sampling
X = rng.random(N)
r = a / np.sqrt(X**(-2/3) - 1)
u = rng.normal(size=(N,3)); u /= np.linalg.norm(u, axis=1)[:,None]
pos = (r[:,None]*u).astype(np.float32)
m = np.full(N, M/N, dtype=np.float32)
h = np.full(N, 0.05, dtype=np.float32)

pos_d, m_d, s_d = cp.asarray(pos), cp.asarray(m), cp.asarray(h)
t0=time.time(); ad = direct_accel(pos_d, m_d, s_d); cp.cuda.Stream.null.synchronize(); t_direct=time.time()-t0
print(f"direct: {t_direct*1e3:.1f} ms")

for theta in (0.3, 0.5, 0.7, 1.0):
    tree = Octree(levels=11, theta=theta)
    t0=time.time()
    order, ps, ms, ss = tree.build(pos_d, m_d, s_d)
    ab = tree.accel(ps, ms, ss)
    cp.cuda.Stream.null.synchronize(); tb=time.time()-t0
    # map back to original ordering
    a_back = cp.empty_like(ab); a_back[order] = ab
    d = cp.asnumpy(a_back); dd = cp.asnumpy(ad)
    mag = np.linalg.norm(dd, axis=1)
    rel = np.linalg.norm(d-dd, axis=1)/(mag+1e-12)
    print(f"theta={theta:<4} nodes={tree.nnode:<8d} build+walk={tb*1e3:7.1f} ms  "
          f"median err={np.median(rel)*100:.3f}%  99%={np.percentile(rel,99)*100:.3f}%  max={rel.max()*100:.2f}%")
