import os, subprocess, sys, textwrap, time, socket, re, collections
CODE = textwrap.dedent('''
import time, sys, os
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
rclpy.init(); t0=time.monotonic(); n=Node("x"+str(os.getpid()))
p=n.create_publisher(String,"/x",5)
rows=[]; m=String(data="a"*100)
while time.monotonic()<t0+11:
    a=time.monotonic(); p.publish(m); b=time.monotonic(); rows.append((b-a,a-t0))
    time.sleep(0.0005)
rows.sort(reverse=True)
print("TOP ms@s",[(round(d*1e3,1),round(t,2)) for d,t in rows[:7]],"n",len(rows),flush=True)
os._exit(0)
''')
def raw():
    s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); d=[]
    for i in range(246):
        a=time.monotonic(); s.sendto(b"x"*496,("127.0.0.1",27410+2*(i%123))); d.append(time.monotonic()-a)
    return round(sum(d)*1e3,2),round(max(d)*1e3,2)
for i in range(6): print("RAW total/max ms",raw()); time.sleep(3)
def go(label,rng,strace=False):
    env=dict(os.environ,ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",RMW_IMPLEMENTATION="rmw_fastrtps_cpp",ROS_DOMAIN_ID="41")
    x=open("python/cli/src/openral_cli/fastdds_large_data.xml").read().replace("<maxInitialPeersRange>120","<maxInitialPeersRange>%d"%rng)
    open("/tmp/p.xml","w").write(x); env["FASTRTPS_DEFAULT_PROFILES_FILE"]="/tmp/p.xml"
    sub=subprocess.Popen(["ros2","topic","echo","/x","std_msgs/msg/String"],env=env,stdout=subprocess.DEVNULL)
    pre=["strace","-f","-tt","-T","-o","/tmp/st.txt"] if strace else []
    ps=[subprocess.Popen((pre if k==0 else [])+[sys.executable,"-c",CODE],env=env,stdout=subprocess.PIPE,text=True) for k in range(2)]
    for p in ps: print(label,p.communicate()[0].strip(),flush=True)
    sub.kill(); sub.wait()
for i in range(8): go("r120",120)
for i in range(4): go("r8",8)
go("strace",120,True)
slow=[]
for l in open("/tmp/st.txt"):
    m=re.search(r"<([\d.]+)>$",l.strip())
    if m and float(m[1])>0.003 and not re.search(r"futex|nanosleep|recv|poll|epoll|wait4|select",l): slow.append((float(m[1]),l.strip()[:190]))
for s in sorted(slow,reverse=True)[:30]: print("SLOWCALL",s)
c=collections.Counter(re.match(r"\d+\s+(\d+:\d+:\d+\.\d)",l)[1] for l in open("/tmp/st.txt") if "sendto(" in l)
print("SENDS per 0.1 s",[(k,v) for k,v in sorted(c.items()) if v>30])
