# Workload budget for WM-chip spec v1 (see wm_chip_spec_v1.md §8). Kmax=4 slots, E=12 directed edges.
K=4; E=K*(K-1)
ds,dg,da,do,dr = 48,32,8,16,8   # slot state, global, action, obs/slot, edge rel feats (dp2,dist2,pad)
H=96; He=64; Hg=64; Hd=32; Hr=64; dm=32
# (name, in, out, instances per frame)
L=[
 ("dec1", ds, Hd, K), ("dec2", Hd, do, K),                       # obs decoder (prior prediction)
 ("edge1",2*ds+dr, He, E), ("edge2", He, He, E), ("edge3", He, dm, E),
 ("in1", dg+dm+da, H, K), ("in2", H, H, K),
 ("gru_x", H, 3*ds, K), ("gru_h", ds, 3*ds, K),
 ("gobs1", ds+dg+2*do, Hg, K), ("gobs2", Hg, dg, 1),
 ("sobs1", ds+dg+2*do, H, K), ("sobs2", H, H, K), ("sobs3", H, ds, K),
 ("rew1", dg+ds, Hr, 1), ("rew2", Hr, 2, 1),
]
P=sum(i*o+o for _,i,o,_ in L); M=sum(i*o*n for _,i,o,n in L)
print("params",P,"MACs/frame fwd",M, "reuse",round(M/P,2))
for n,i,o,c in L: print(f"  {n:6s} {i:4d}x{o:4d} x{c:2d}  w={i*o+o:6d} mac={i*o*c:7d}")
# activation storage per frame for BPTT: inputs of every linear (x instances) + GRU gates (r,z,n,h) + LN stats
act=sum(i*n for _,i,o,n in L)+K*4*ds+ (K*ds+dg)*2
print("act words/frame",act)
for T in (8,16,32):
    print(f" T={T}: act {act*T*2/1024:.1f} KB (16-bit)")
print("weights 16b KB",P*2/1024,"momentum 16b KB",P*2/1024)
for f in (100e6,200e6):
  for lanes in (32,64):
    cyc=3*M/lanes/0.7
    print(f"{f/1e6:.0f}MHz {lanes} MAC util0.7: learn frames/s={f/cyc:.0f}, infer/imagine frames/s={f/(M/lanes/0.7):.0f}")
