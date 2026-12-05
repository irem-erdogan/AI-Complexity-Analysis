import os
import time
import threading
import psutil
import torch
from codecarbon import EmissionsTracker

class ResourceMonitor:
    def __init__(self, interval=0.05):
        self.process = psutil.Process(os.getpid())
        self.interval = interval
        self.peak_ram_mb = 0.0
        self._running = False
        self._thread = None

    def _track_ram(self):
        while self._running:
            mem_mb = self.process.memory_info().rss / (1024 * 1024)
            if mem_mb > self.peak_ram_mb:
                self.peak_ram_mb = mem_mb
            time.sleep(self.interval)

    def start(self):
        self.peak_ram_mb = self.process.memory_info().rss / (1024 * 1024)
        self._running = True
        self._thread = threading.Thread(target=self._track_ram, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join()
        return self.peak_ram_mb

def run_with_profiling(func, project_name, output_dir="results/codecarbon"):
    os.makedirs(output_dir, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    ram_monitor = ResourceMonitor()
    tracker = EmissionsTracker(
        project_name=project_name,
        output_dir=output_dir,
        save_to_file=False,
        log_level="error"
    )
    
    ram_monitor.start()
    tracker.start()
    start_time = time.perf_counter()
    
    result = func()
    
    if use_cuda:
        torch.cuda.synchronize()
        
    elapsed_time = time.perf_counter() - start_time
    tracker.stop()
    peak_ram_mb = ram_monitor.stop()
    
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if use_cuda else 0.0
    energy_kwh = tracker.final_emissions_data.energy_consumed
    energy_joules = energy_kwh * 3_600_000
    
    return result, {
        "time_sec": elapsed_time,
        "peak_ram_mb": peak_ram_mb,
        "peak_vram_mb": peak_vram_mb,
        "energy_kwh": energy_kwh,
        "energy_joules": energy_joules
    }