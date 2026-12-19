"""Physical and event diagnostics on already evaluated states, no free rollouts."""
import math
import numpy as np
from s12_road import footprint
from s15_events import _risk_flags
from s3s4_closedloop import wrap

def physical(f,c,targets,road=True):
    rows={}
    for aid in sorted(set(targets)):
        if not all(aid in fr['agents'] for fr in f.history+c.history):continue
        fs=[fr['agents'][aid] for fr in f.history];cs=[fr['agents'][aid] for fr in c.history]
        d=np.array([math.hypot(x['x']-y['x'],x['y']-y['y']) for x,y in zip(fs,cs)]);dv=np.array([abs(x['v']-y['v']) for x,y in zip(fs,cs)])
        a=np.array([q['plant'][aid][0] for q in c.r10_action_log]);fa=np.array([q['plant'][aid][0] for q in f.r10_action_log]);o=np.array([q['plant'][aid][1] for q in c.r10_action_log]);fo=np.array([q['plant'][aid][1] for q in f.r10_action_log]);dt=c.dt
        cmd=np.array([q['commands'][aid] for q in c.r10_action_log]);fcmd=np.array([q['commands'][aid] for q in f.r10_action_log]);rr={'mean_displacement_m':float(d.mean()),'terminal_displacement_m':float(d[-1]),'mean_abs_speed_change_mps':float(dv.mean()),'terminal_abs_speed_change_mps':float(dv[-1]),'integrated_abs_actual_accel_difference_mps':float(np.abs(a-fa).sum()*dt),'integrated_abs_actual_yawrate_difference_rad':float(np.abs(o-fo).sum()*dt),'integrated_abs_command_accel_difference_mps':float(np.abs(cmd[:,0]-fcmd[:,0]).sum()*dt),'integrated_abs_command_yawrate_difference_rad':float(np.abs(cmd[:,1]-fcmd[:,1]).sum()*dt),'max_jerk_mps3':float(np.max(np.abs(np.diff(a)))/dt) if len(a)>1 else 0.}
        if road:
            off=[footprint(fr['agents'][aid],c.static_map)['state'] for fr in c.history[::5]];rr.update(road_sampled_offroad=sum(x is True for x in off),road_sampled_unknown=sum(x is None for x in off),road_sampled_n=len(off))
        if aid!='AV':
            gaps=[];ttcs=[]
            for fr in c.history:
                _,_,g,t=_risk_flags(fr['agents']['AV'],fr['agents'][aid]);
                if g is not None and math.isfinite(g):gaps.append(g)
                if t is not None and math.isfinite(t):ttcs.append(t)
            rr.update(min_gap_m=min(gaps,default=None),min_ttc_s=min(ttcs,default=None))
        rows[aid]=rr
    return rows

def factual_metrics(w):
    hist=[fr['agents']['AV'] for fr in w.history];p=hist[0];q=hist[-1];d=sum(math.hypot(a['x']-b['x'],a['y']-b['y']) for a,b in zip(hist,hist[1:]));v=np.array([x['v'] for x in hist]);a=np.array([x['a'] for x in hist]);off=[footprint(x,w.static_map)['state'] for x in hist[::5]]
    from jiicd_map import point_segment_dist
    lane_errors=[min((point_segment_dist(x['x'],x['y'],a,b) for a,b,theta,L in w.static_map.lanes),default=None) for x in hist] if w.static_map else []
    lane_errors=[x for x in lane_errors if x is not None]
    return {'path_length_m':d,'net_progress_m':math.hypot(q['x']-p['x'],q['y']-p['y']),'mean_speed_mps':float(v.mean()),'terminal_speed_mps':float(v[-1]),'mean_abs_accel_mps2':float(np.abs(a).mean()),'max_abs_jerk_mps3':float(np.abs(np.diff(a)).max()/w.dt),'stopped_fraction':float((v<.2).mean()),'mean_nearest_lane_distance_m':float(np.mean(lane_errors)) if lane_errors else None,'offroad_sampled':sum(x is True for x in off),'unknown_road_sampled':sum(x is None for x in off),'n_road_samples':len(off),'branches':{k:sum(x['ego_branch']==k for x in w.r10_action_log) for k in sorted({x['ego_branch'] for x in w.r10_action_log})}}

# Separate from search feedback; does not change the frozen signature.
def witnesses(full):
    return sorted((m,e['type'],str(e['peer'])) for m,v in full['model_records'].items() for e in (v.get('event_witnesses') or []) if e['is_new_grid_event'] and v.get('new_failure_indicator') is True)
