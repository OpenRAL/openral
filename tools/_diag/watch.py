"""Outside view: CPU heartbeats, and /proc of every ROS process while a publish is slow."""
import mmap, os, struct, sys, time, glob, multiprocessing as mp
def beat(cpu):
    os.sched_setaffinity(0,{cpu}); last=time.monotonic()
    while True:
        time.sleep(0.002); n=time.monotonic()
        if n-last>0.03: print("DIAG FREEZE cpu%d gap %.0f ms ending %.3f"%(cpu,(n-last)*1e3,time.time()),flush=True)
        last=n
def rd(p):
    try: return open(p).read().strip()
    except OSError as e: return "?"+str(e.errno)
def snap(tag):
    for d in glob.glob("/proc/[0-9]*"):
        c=rd(d+"/cmdline").replace("\0"," ")
        if "cloud_transport_probe" not in c and "robot_self_filter" not in c: continue
        if "ros2 run" in c: continue
        r="filter" if "robot_self_filter" in c and "probe.py" not in c else c.split("probe.py")[1].split()[0]
        for t in glob.glob(d+"/task/*"):
            st=rd(t+"/stat").rsplit(")",1)[-1].split(); sy=rd(t+"/syscall").split()
            print("DIAG",tag,r,os.path.basename(t),rd(t+"/comm"),st[0] if st else "?","cpu",st[36] if len(st)>36 else "?","utime",st[11:13],"wchan",rd(t+"/wchan"),"sys",sy[:3],"|",rd(t+"/stack").replace("\n"," < ")[:260],flush=True)
f=open("/tmp/pubstate","r+b"); m=mmap.mmap(f.fileno(),8)
for c in range(os.cpu_count()): mp.Process(target=beat,args=(c,),daemon=True).start()
seen=0.0; k=0
while True:
    t,=struct.unpack("d",m[:8]); n=time.monotonic()
    if t and n-t>0.02:
        if t!=seen: seen=t; k=0
        if k<3 and n-t>0.02+0.06*k: snap("S%d@%.0fms wall %.3f"%(k,(n-t)*1e3,time.time())); k+=1
    time.sleep(0.002)
