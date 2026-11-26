"""Try physics settings for a vertical grasp; print lift result."""
import itertools, numpy as np, mujoco
from pickplace.env import PickPlaceEnv
scale=np.array([0.008,0.008,0.005])
def attempt(force, cone, impr, solref, pitch=1.5212, cube_x=0.28, dx=-0.0125, z=0.012):
    env=PickPlaceEnv(); m,d=env.model,env.data; env._pitch_sum=pitch
    gi=env._act[5]; m.actuator_forcerange[gi]=[-force,force]
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC if cone else mujoco.mjtCone.mjCONE_PYRAMIDAL
    m.opt.impratio=impr
    m.geom_solref[env._cube_geom]=[solref,1.0]
    info=env.reset(seed=0, options={"cube_xy":[cube_x,0.0],"cube_yaw":0.0})[1]
    def goto(p, grip, n):
        nonlocal info
        for _ in range(n):
            dd=(np.array(p)-info["eef_target"])/scale
            info=env.step(np.concatenate([np.clip(dd,-1,1),[0],[1.0 if grip else -1.0]]))[4]
    c=info["cube_xyz"]
    goto([c[0]+dx,0,0.06],False,40); goto([c[0]+dx,0,z],False,30); goto([c[0]+dx,0,z],True,15)
    gq_hold=d.qpos[5]
    goto([c[0]+dx,0,0.06],True,30)
    return info["cube_xyz"][2], gq_hold, d.qpos[5]
if __name__=="__main__":
    for force,cone,impr,solref in itertools.product([3.35,1.0,0.5,0.25],[False,True],[1,10],[0.02,0.005]):
        cz,gh,ge=attempt(force,cone,impr,solref)
        print(f"force={force:<5} elliptic={cone!s:<5} impratio={impr:<3} solref={solref:<6} -> cube_z={cz*1000:6.1f}mm gq_hold={gh:+.3f} gq_end={ge:+.3f}")
