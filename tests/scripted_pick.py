"""Scripted pick-and-place probe: drive eef target via actions, print what happens."""
import sys
import numpy as np
from pickplace.env import PickPlaceEnv

def run(yaw=0.0, roll_off=0.0, dx=0.0, verbose=True):
    env = PickPlaceEnv()
    obs, info = env.reset(seed=0, options={"cube_xy": [0.30, 0.0], "cube_yaw": yaw})
    scale = np.array([0.008, 0.008, 0.005])
    def goto(p, grip, n, roll=0.0):
        nonlocal info
        for _ in range(n):
            d = (np.array(p) - info["eef_target"]) / scale
            a = np.concatenate([np.clip(d, -1, 1), [np.clip((roll - env._roll_target)/0.1, -1, 1)], [1.0 if grip else -1.0]])
            _, _, term, trunc, info = env.step(a)
        if verbose:
            print(f"goal={np.round(p,3)} eef={np.round(info['eef_xyz'],3)} cube={np.round(info['cube_xyz'],3)} "
                  f"stage={info['stage']} grasped={info['grasped']} grip_q={env.data.qpos[5]:+.3f} ik={info['ik_error']*1000:.1f}mm")
        return info
    c = info["cube_xyz"]; cz = c[2]
    goto([c[0]+dx, c[1], 0.06], False, 40, roll_off)
    goto([c[0]+dx, c[1], max(0.008, cz)], False, 30, roll_off)
    goto([c[0]+dx, c[1], max(0.008, cz)], True, 15, roll_off)
    goto([c[0]+dx, c[1], 0.06], True, 30, roll_off)
    goto([0.39+dx, 0.0, 0.06], True, 40, roll_off)
    goto([0.39+dx, 0.0, max(0.008, cz)+0.002], True, 30, roll_off)
    goto([0.39+dx, 0.0, max(0.008, cz)+0.002], False, 15, roll_off)
    i = goto([0.39+dx, 0.0, 0.07], False, 30, roll_off)
    return i

if __name__ == "__main__":
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    run(dx=dx)
