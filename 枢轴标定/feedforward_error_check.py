# -*- coding: utf-8 -*-
"""用标定数据反算前馈步数，分解误差来源。"""
import json, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import calibrate_axis as C

cal=json.load(open(HERE/"axis_calibration_result.json",encoding="utf-8"))
v_global=np.array(cal["pivot"]["rod_vector_camera2_mm"])
a=np.array(cal["yaw"]["axis_camera2"]); alpha=cal["yaw"]["rad_per_step"]
b=np.array(cal["pitch"]["axis_camera2"]); beta=cal["pitch"]["rad_per_step"]
T=np.array(cal["translation_mapping"]["matrix_camera2_per_step"])
step_mm=np.array([cal["translation_mapping"]["step_mm_per_step"][k] for k in "xyz"])

folders=sorted((p for p in C.CAPTURE_DIR.iterdir() if p.is_dir()), key=lambda p:int(p.name))
recs=[json.loads((f/"data.json").read_text(encoding="utf-8"))|{"folder":f.name} for f in folders]
steps=np.array([[r["X"],r["Y"],r["Z"]] for r in recs],float)
yaw=np.array([r["1380_1"] for r in recs],float); pitch=np.array([r["1380_2"] for r in recs],float)
ref=next(i for i,r in enumerate(recs) if r["1380_1"]==0 and r["1380_2"]==0)

def rot(axis,ang):
    axis=axis/np.linalg.norm(axis)
    K=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    return np.eye(3)+np.sin(ang)*K+(1-np.cos(ang))*(K@K)
def Rof(y,p,a=a,b=b,alpha=alpha,beta=beta):
    return rot(a,alpha*y)@rot(b,beta*p)
def replay(v,T,init=ref,a=a,b=b,alpha=alpha,beta=beta,ignore_pitch=False):
    P=(steps[init]@T)+Rof(yaw[init], 0 if ignore_pitch else pitch[init],a,b,alpha,beta)@v
    out=[]
    for i in range(len(recs)):
        pp=0 if ignore_pitch else pitch[i]
        t=P-Rof(yaw[i],pp,a,b,alpha,beta)@v
        out.append(t@np.linalg.inv(T))
    return np.array(out)-steps

def report(name,E):
    print(f"\n== {name}")
    for k,ax in enumerate("XYZ"):
        print(f"  {ax}: RMS {np.sqrt((E[:,k]**2).mean()):7.1f} 步 "
              f"({np.sqrt((E[:,k]**2).mean())*step_mm[k]*1000:6.1f} μm), "
              f"max {np.abs(E[:,k]).max():7.1f} 步")
    for p in (0,100,200):
        m=pitch==p
        print(f"  pitch={p}: RMS 步数 {np.round(np.sqrt((E[m]**2).mean(0)),0)}")

# 参考旋转矩阵（per_capture 的旋转向量）
Rref=np.array([C._expm(np.radians(np.array(p["board_rotation_vector_deg"]))) for p in cal["per_capture"]])
t_cam=steps@T
piv0=C.pivot_fit(Rref[pitch==0],t_cam[pitch==0])
v_yaw=piv0["v"]

# C: Z 轴步长乘 0.46 后重新拟合 v
Tz=T.copy(); Tz[2]*=0.46
pivz=C.pivot_fit(Rref,steps@Tz)
v_z=pivz["v"]

E0=replay(v_global,T)
report("全局结果（当前前馈）",E0)
report("仅用 pitch=0 的杆向量", replay(v_yaw,T))
report("忽略 pitch 补偿", replay(v_global,T,ignore_pitch=True))

# 正交化 pitch 轴
b_orth=b-(a@b)*a; b_orth/=np.linalg.norm(b_orth)
report("pitch 轴正交化（90°）", replay(v_global,T,b=b_orth))

# Z 步长修正
report("Z 步长 ×0.46（仍用全局 v）", replay(v_global,Tz))
report("Z 步长 ×0.46 + 重新拟合 v", replay(v_z,Tz))
print("\n杆长: 全局 %.2f, 仅pitch=0 %.2f, Z×0.46重拟合 %.2f mm"%(
    np.linalg.norm(v_global),np.linalg.norm(v_yaw),np.linalg.norm(v_z)))
