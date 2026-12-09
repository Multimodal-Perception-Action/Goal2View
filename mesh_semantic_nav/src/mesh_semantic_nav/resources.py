"""Own-process resource sampling; never modifies other GPU jobs."""
import os
import subprocess
import threading
import time


class ResourceMonitor:
    def __init__(self):
        self.samples=[]; self.stop_event=threading.Event(); self.started=time.perf_counter()
        self.thread=threading.Thread(target=self._run,daemon=True); self.thread.start()

    def _run(self):
        import psutil
        process=psutil.Process(os.getpid()); gpu_mib=None; iteration=0
        while not self.stop_event.is_set():
            if iteration%10==0:
                try:
                    text=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2).stdout
                    own=[int(line.split(',')[1].strip()) for line in text.splitlines() if line.split(',')[0].strip()==str(os.getpid())]
                    gpu_mib=sum(own) if own else None
                except (OSError,ValueError,subprocess.TimeoutExpired): gpu_mib=None
            try:
                self.samples.append({'wall_s':time.perf_counter()-self.started,'rss_bytes':process.memory_info().rss,
                                     'cpu_s':sum(process.cpu_times()[:2]),'own_gpu_memory_mib':gpu_mib})
            except psutil.Error: return
            iteration+=1; self.stop_event.wait(.5)

    def close(self):
        self.stop_event.set(); self.thread.join(timeout=3)
        gpu=[x['own_gpu_memory_mib'] for x in self.samples if x['own_gpu_memory_mib'] is not None]
        return {'peak_rss_bytes':max((x['rss_bytes'] for x in self.samples),default=0),
                'peak_own_gpu_mib':max(gpu) if gpu else None,'samples':self.samples,
                'scope':'current_process_RSS_and_NVIDIA_compute_accounting; graphics_only_allocations_may_be_unreported'}
