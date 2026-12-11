"""Server-local service and gate supervision, independent of SSH sessions and tunnels."""
import fcntl,json,os,socket,subprocess,time
from pathlib import Path
D=Path(__file__).resolve().parent
N=Path("/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/vlfm-belief")
SERVICES={"grounding_dino":(3,36271),"blip2itm":(3,36272),"sam":(2,36273),"yolov7":(2,36274)}
procs={}
def live(port):
 try:
  with socket.create_connection(("127.0.0.1",port),timeout=.4):return True
 except OSError:return False
def locked(path):
 with path.open("a") as f:
  try:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   return False
  except (BlockingIOError,PermissionError):return True
def launch(name,argv,env):
 out=(D/"logs"/("host-"+name+".log")).open("a")
 try:
  handle=subprocess.Popen(argv,cwd=D,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
 finally:out.close()
 procs[name]=handle
 print(time.time(),"launched",name,handle.pid,flush=True)
def main():
 lock=(D/"hostwatch.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 env=dict(os.environ)
 assert not env.get("SSH_TTY")
 for k in ("SSH_CLIENT","SSH_CONNECTION","SSH_AUTH_SOCK"):env.pop(k,None)
 unreachable={}
 while True:
  if all((D/"results"/(s+"-full.json")).is_file() for s in ("mp3d","hssd")):break
  ready=True
  for name,(gpu,port) in SERVICES.items():
   if live(port):
    unreachable.pop(name,None);continue
   ready=False
   now=time.monotonic()
   if name not in unreachable:unreachable[name]=now;continue
   if now-unreachable[name]<10 or (name in procs and procs[name].poll() is None):continue
   e=dict(env,NATIVE_DEVICE=str(gpu),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
   if name=="blip2itm":e["VLFM_ITM_SERVICE"]="1"
   launch(name,["bash",str(D/"lane.sh"),"VLFM","-m","vlfm.vlm."+name,"--port",str(port)],e)
   unreachable[name]=now
  if ready and not locked(D/"cohort.lock") and ("cohort" not in procs or procs["cohort"].poll() is not None):
   paths=[D/"status"/(s+".json") for s in ("hssd","mp3d")]
   blocked=False
   for path in paths:
    if not path.exists():continue
    state=json.loads(path.read_bytes())
    if state.get("status")=="runtime_error":
     trace=Path(state["log"]).read_text(errors="replace")[-8000:]
     if not any(x in trace for x in ("Connection refused","Read timed out","Request timed out","CUDA out of memory","out of memory")):
      blocked=True
   if not blocked:launch("cohort",["python3",str(D/"cohort.py")],env)
  if not locked(D/"publish.lock") and ("publish" not in procs or procs["publish"].poll() is not None):
   launch("publish",["python3",str(D/"publish_after.py")],env)
  state={"host_pid":os.getpid(),"flags":{"all_local":True,"agent_images_leave_host":False},
    "loopback_services":{k:live(p) for k,(_,p) in SERVICES.items()},"cohort_lock_held":locked(D/"cohort.lock"),
    "publish_lock_held":locked(D/"publish.lock"),"updated_epoch":time.time()}
  dest=D/"status/host-watch.json";tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(state));tmp.replace(dest)
  time.sleep(5)
if __name__=="__main__":main()
