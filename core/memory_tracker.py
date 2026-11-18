import time
import threading
import psutil
import os
import torch

class PeakMemoryTracker:
    """
    Check the peak memory usage of RAM and VRAM (if cuda is available and used).
    Tracker is built as a Context Manager object, thus tracking can be done with a "with" clause.

    Inputs:
    - torch.device device: Device that is use for training (CPU or CUDA).
    - float interval: Logging interval in seconds (How often the RAM is polled).

    Outputs:
    - PeakMemoryTracker: PeakMemoryTracker class.
    """
    
    def __init__(self, device: torch.device, interval: float = 0.01):
        self.device = device
        self.interval = interval
        self.process = psutil.Process(os.getpid())
        self.peak_cpu_bytes = 0
        self.peak_gpu_bytes = 0
        self._stop_event = threading.Event()
        self._thread = None

    def poll_cpu(self):
        """
        RAM checking loop, run in an indiviudal thread.
        """
        while not self._stop_event.is_set():
            mem = self.process.memory_info().rss
            if mem > self.peak_cpu_bytes:
                self.peak_cpu_bytes = mem
            time.sleep(self.interval)

    def __enter__(self):
        """
        Start method: Uses the CUDA peak memory tracker and runs the RAM checker in a separate thread.

        Outputs:
        - PeakMemoryTracker: Class of the tracker to the context manager variable.
        """
        # Reset GPU peak stats before the timeframe begins
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        
        # Start CPU polling thread
        self.peak_cpu_bytes = self.process.memory_info().rss
        self._stop_event.clear()
        self._thread = threading.Thread(target=self.poll_cpu, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Stop method: Stops the RAM checker thread and reads out cuda peak memory stats. 
        """
        # Stop CPU polling
        self._stop_event.set()
        self._thread.join()

        # Read GPU peak stats
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            self.peak_gpu_bytes = torch.cuda.max_memory_allocated(self.device)


    # Properties to read the peak usages of CPU and GPU individually
    @property
    def peak_cpu_mb(self):
        return self.peak_cpu_bytes / (1024 ** 2)

    @property
    def peak_gpu_mb(self):
        return self.peak_gpu_bytes / (1024 ** 2)
