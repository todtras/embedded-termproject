import sys, numpy as np, mujoco
from pickplace.env import PickPlaceEnv
scale=np.array([0.008,0.008,0.005])
def trial(env, cube_x, dx, z, roll=0.0, dy=0.0, yaw=0.0):
    info = env.reset(seed=0, options={"cube_xy":[cube_x,0.0],"cube_yaw":yaw})[1]
    def goto(p, grip, n):
        nonlocal info
        for _ in range(n):
            dd=(np.array(p)-info["eef_target"])/scale
            a=np.concatenate([np.clip(dd,-1,1),[np.clip((roll-env._roll_target)/0.1,-1,1)],[1.0 if grip else -1.0]])
            info=env.step(a)[4]
    c=info["cube_xyz"]
    goto([c[0]+dx,c[1]+dy,0.06],False,40); goto([c[0]+dx,c[1]+dy,z],False,30)
    goto([c[0]+dx,c[1]+dy,z],True,15); goto([c[0]+dx,c[1]+dy,0.06],True,30)
    return info, env
if __name__=="__main__":
    pitch=float(sys.argv[1]); cube_x=float(sys.argv[2])
    env=PickPlaceEnv(); env._pitch_sum=pitch
    for dx in np.arange(-0.03,0.0001,0.0025):
        row=[]
        for z in [0.008,0.012,0.016,0.020,0.025]:
            info,_=trial(env,cube_x,dx,z)
            row.append(f"{info['cube_xyz'][2]*1000:5.1f}")
        print(f"dx={dx:+.4f} cube_z(mm) at z=8,12,16,20,25: {' '.join(row)}  gq={env.data.qpos[5]:+.2f}")
