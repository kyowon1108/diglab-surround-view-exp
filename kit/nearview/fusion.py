"""Sparse causal point-track reference. No ground truth is read in this module."""
from dataclasses import dataclass
import numpy as np
from .tools import read,save,unit,vec,xyz,num

METHODS = ('B','C','C_no_gate','C_one')
COLUMNS = 'scene t track cam crop cx cy cz dx dy dz range_m floor_z quality f_px sigma_px visible'
DEFAULTS = dict(score_min=2.0, baseline_m=0.08, angle_deg=2.0, huber_m=0.18,
                max_floor_m=15.0, min_gap_m=0.04, win_margin=1.0, min_votes=2,
                width_m=1.96,length_m=4.87, duplicate_cm=10., max_age_s=2.0)


@dataclass
class Measurement:
    scene: str
    t: float
    track: str
    cam: str
    crop: str
    c: np.ndarray
    d: np.ndarray
    distance: float
    floor: float
    quality: float
    focal: float
    sigma: float
    normal: object

    @property
    def point(self):
        return self.c + self.d*self.distance


def parse(row):
    d = unit(vec(row,'d'))
    n = None
    if row.get('nx','')!='':
        n = vec(row,'n')
        n = unit(n - np.dot(n,d)*d)
    m = Measurement(row['scene'],num(row['t']),row['track'],row['cam'],row['crop'],
                    vec(row,'c'),d,num(row['range_m']),num(row['floor_z']),num(row['quality']),
                    num(row['f_px']),num(row['sigma_px']),n)
    if not (0 < m.quality <= 1 and m.focal>0 and m.sigma>0 and m.distance>0):
        raise ValueError(f'invalid observation at {m.scene}, {m.t}, {m.track}')
    return m


def dedup(rows):
    """Do not count virtual crops with the same physical origin as independent votes."""
    best = {}
    for r in rows:
        if str(r['visible'])=='0':
            continue
        if str(r['visible'])!='1':
            raise ValueError('visible must be 0 or 1')
        m = parse(r)
        key = m.scene,m.t,m.track,m.cam
        if key in best and np.linalg.norm(best[key].c-m.c)>1e-4:
            raise ValueError('conflicting physical camera positions for two crops')
        if key not in best or (m.quality,m.crop)>(best[key].quality,best[key].crop):
            best[key]=m
    return [best[k] for k in sorted(best)]


def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b),-1.,1.))))


def independent(u,v,cfg):
    return (np.linalg.norm(u.c-v.c)>=cfg['baseline_m'] and
            angle(u.d,v.d)>=cfg['angle_deg'])


def candidates(m,cfg):
    a = m.point
    if m.d[2] >= -1e-6:
        return [a]
    s = (m.floor-m.c[2])/m.d[2]
    if 0 < s < cfg['max_floor_m'] and abs(s-m.distance)>cfg['min_gap_m']:
        return [a,m.c+s*m.d]
    return [a]


def residuals(points,m):
    """Local tangent-plane pixel approximation. A normal reduces it to a signed scalar."""
    r = np.asarray(points)-m.c
    z = r @ m.d
    if np.any(z<=1e-6):
        return None
    offset = m.focal*(r/z[:,None]-m.d)
    if m.normal is not None:
        offset = (offset @ m.normal)[:,None]
    return offset/m.sigma


def update_mean(x,w,m,cfg):
    # Huber weight caps the influence of long range outliers.
    delta = np.linalg.norm(m.point-x)
    a = m.quality*min(1.,cfg['huber_m']/max(1e-10,delta))
    return (w*x+a*m.point)/(w+a), w+a


class State:
    """Maintain one track. A reset starts a new episode after long gaps."""
    def __init__(self, m, method, cfg):
        self.method, self.cfg = method,cfg
        self.last = self.first = self.voter = m
        self.pts = candidates(m,cfg) if method in ('C','C_no_gate') else [m.point]
        self.cost = np.zeros(len(self.pts))
        self.votes = self.winner = 0
        self.weight = m.quality
        self.status = 'pending' if len(self.pts)>1 else 'single'
        self.score = None

    def step(self,m):
        self.last=m
        self.score=None
        if self.method=='B' or len(self.pts)==1:
            if self.method=='B' or independent(self.voter,m,self.cfg):
                self.pts[0],self.weight=update_mean(self.pts[0],self.weight,m,self.cfg)
                self.voter=m
            return
        e=residuals(self.pts,m)
        if e is None:
            return
        self.score=float(np.linalg.norm(e[0]-e[1]))
        # Always require genuine camera displacement, even when the score gate is off.
        if not independent(self.voter,m,self.cfg):
            return
        if self.method=='C' and self.score<self.cfg['score_min']:
            return
        self.cost += m.quality*np.minimum(np.linalg.norm(e,axis=1),6.)
        self.votes+=1
        self.voter=m
        if self.votes>=self.cfg['min_votes'] and abs(self.cost[0]-self.cost[1])>=self.cfg['win_margin']:
            self.winner=int(np.argmin(self.cost))
            self.status='floor' if self.winner else 'range'
        # Both hypotheses remain revisable. Never interpolate across two surfaces.

    def output(self,m):
        return dict(scene=m.scene,t=m.t,track=m.track,method=self.method,
                    **xyz('p',self.pts[self.winner]),status=self.status,
                    separation_sigma=self.score,votes=self.votes,
                    candidates=len(self.pts))


def infer(rows,cfg):
    states, result = {},{}
    for m in dedup(rows):
        for method in METHODS:
            key=m.scene,m.track,method
            state=states.get(key)
            if state is None or m.t-state.last.t>cfg['max_age_s']:
                state=states[key]=State(m,method,cfg)
            else:
                state.step(m)
            # one output per frame and track, including simultaneous physical cameras
            result[m.scene,m.t,m.track,method]=state.output(m)
    if not result:
        raise ValueError('no visible observations')
    return list(result.values())


def export_samples(scene,t,cam,crop,ids,center,rays,ranges,quality,floor_z,focal_px,sigma_px):
    """Use after from_pixels(). ids are existing associations; never computed from labels."""
    for key,ray,d,w in zip(ids,rays,ranges,quality,strict=True):
        yield dict(scene=scene,t=t,track=key,cam=cam,crop=crop,
                   **xyz('c',center),**xyz('d',unit(ray)),range_m=d,
                   floor_z=floor_z,quality=w,f_px=focal_px,sigma_px=sigma_px,visible=1)
